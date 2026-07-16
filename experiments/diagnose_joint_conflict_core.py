from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import diagnose_joint_skeleton_connector_assignment as joint_bounded  # noqa: E402
from experiments import route_actual_derived_macro_feasible_candidates as macro_routing  # noqa: E402
from experiments.stage6d7_run_metadata import (  # noqa: E402
    build_run_metadata,
    finalize_run_metadata,
    prepare_clean_output,
    write_run_metadata,
)
from k16_router.cpsat_router import solve_route_options  # noqa: E402
from k16_router.joint_conflict_core import (  # noqa: E402
    ConflictCoreConfig,
    build_core_conflict_graph,
    diagnose_hall_like_deficiencies,
    diagnose_joint_unsat_core,
    enumerate_max_assignable_witnesses,
    select_targeted_joint_options,
)
from k16_router.joint_skeleton_connector_assignment import (  # noqa: E402
    JointAssignmentConfig,
    generate_joint_options_for_layer,
    run_joint_then_detailed,
)
from k16_router.problem import GRID_COORDS  # noqa: E402
from k16_router.terminal import build_terminal_boxes  # noqa: E402

DEFAULT_MACRO = ROOT / "outputs/legal_layer_pool/body_skeleton_scan_actual_derived_full/macro_feasible_candidates.jsonl"
DEFAULT_TEMPLATES = ROOT / "outputs/legal_layer_pool/body_skeleton_templates/actual_derived_templates_v3.jsonl"
DEFAULT_CALIBRATION = ROOT / "outputs/legal_layer_pool/joint_calibration_v2/summary.json"
DEFAULT_BASELINE = ROOT / "outputs/legal_layer_pool/joint_structural_bounded_v2/summary.json"
DEFAULT_OUTPUT = ROOT / "outputs/legal_layer_pool/joint_conflict_core"
CODE_PATH_VERSION = "stage6d8-conflict-core-guided-v1"
OUTPUT_NAMES = (
    "summary.json",
    "run_metadata.json",
    "joint_conflict_graph_summary.json",
    "max_assignable_witnesses.jsonl",
    "joint_unsat_cores.jsonl",
    "core_edge_pair_conflicts.jsonl",
    "core_blocking_resources.jsonl",
    "hall_like_deficiencies.jsonl",
    "targeted_joint_options.jsonl",
    "guided_joint_trials.jsonl",
    "detailed_trials.jsonl",
    "legal_layers.jsonl",
)


def run_diagnosis(
    *,
    macro_feasible_file: str | Path = DEFAULT_MACRO,
    template_file: str | Path = DEFAULT_TEMPLATES,
    calibration_summary_file: str | Path = DEFAULT_CALIBRATION,
    baseline_summary_file: str | Path = DEFAULT_BASELINE,
    output_dir: str | Path = DEFAULT_OUTPUT,
    candidate_count: int = 2,
    max_witnesses: int = 10,
    max_core_options_per_edge: int = 40,
    time_limit_seconds: float = 20.0,
    max_routes_per_edge: int = 200,
) -> dict[str, Any]:
    calibration = _read_json(calibration_summary_file)
    baseline_checkpoint = _read_json(baseline_summary_file)
    candidate_limit = min(2, max(0, int(candidate_count)))
    candidates = joint_bounded._select_candidates(
        joint_bounded.read_jsonl(macro_feasible_file),
        max_candidates=candidate_limit,
    )
    output = prepare_clean_output(output_dir, OUTPUT_NAMES)
    paths = _output_paths(output)
    for name, path in paths.items():
        if name not in {"summary", "run_metadata", "graph_summary"}:
            path.write_text("", encoding="utf-8")

    run_metadata = build_run_metadata(
        root=ROOT,
        template_file=template_file,
        calibration_layer_ids=calibration.get("calibration_layer_ids", []),
        code_path_version=CODE_PATH_VERSION,
        clean_output=True,
    )
    run_metadata.update(
        {
            "calibration_summary_file": str(calibration_summary_file),
            "baseline_summary_file": str(baseline_summary_file),
            "macro_feasible_file": str(macro_feasible_file),
            "requested_candidate_count": int(candidate_count),
            "effective_candidate_count": candidate_limit,
            "max_witnesses": int(max_witnesses),
            "max_core_options_per_edge": int(max_core_options_per_edge),
            "time_limit_seconds": float(time_limit_seconds),
            "max_routes_per_edge": int(max_routes_per_edge),
        }
    )
    write_run_metadata(paths["run_metadata"], run_metadata)
    _write_json(paths["graph_summary"], {"candidate_graphs": []})

    calibration_passed = joint_bounded._calibration_gate_passes(calibration)
    checkpoint = _baseline_checkpoint_status(
        baseline_checkpoint,
        expected_candidate_hashes=[
            str(candidate.get("edge_set_hash", "")) for candidate in candidates
        ],
    )
    if not calibration_passed:
        summary = _empty_summary(
            calibration_gate_passed=False,
            baseline_checkpoint=checkpoint,
            conclusion="JCORE0: KNOWN_GOOD_JOINT_CALIBRATION_FAILED",
            action="Re-run and pass the 8/8 known-good calibration before conflict-core diagnosis.",
        )
        return _finalize_output(summary, run_metadata, paths)
    if not checkpoint["confirmed"]:
        summary = _empty_summary(
            calibration_gate_passed=True,
            baseline_checkpoint=checkpoint,
            conclusion="JCORE0: BASELINE_CHECKPOINT_MISMATCH",
            action="Reproduce the bounded Stage 6D.7 two-candidate 26/30 checkpoint first.",
        )
        return _finalize_output(summary, run_metadata, paths)

    route_config = macro_routing.build_actual_derived_routing_config(
        time_limit_per_layer=time_limit_seconds,
        max_routes_per_edge=max_routes_per_edge,
        template_file=template_file,
        skeleton_constrained_routing=True,
    )
    joint_config = JointAssignmentConfig(time_limit_seconds=time_limit_seconds)
    core_config = ConflictCoreConfig(
        time_limit_seconds=time_limit_seconds,
        max_witnesses=max_witnesses,
        max_core_options_per_edge=max_core_options_per_edge,
    )

    witness_rows: list[dict[str, Any]] = []
    witness_summary_rows: list[dict[str, Any]] = []
    core_rows: list[dict[str, Any]] = []
    pair_rows: list[dict[str, Any]] = []
    resource_rows: list[dict[str, Any]] = []
    hall_rows: list[dict[str, Any]] = []
    targeted_rows: list[dict[str, Any]] = []
    guided_rows: list[dict[str, Any]] = []
    detailed_rows: list[dict[str, Any]] = []
    legal_rows: list[dict[str, Any]] = []
    graph_summaries: list[dict[str, Any]] = []

    for candidate in candidates:
        candidate_id = candidate.get("candidate_id")
        edge_hash = candidate.get("edge_set_hash")
        edges = [_normalize_edge(edge) for edge in candidate.get("edge_list", [])]
        boxes = build_terminal_boxes(GRID_COORDS, edges, route_config)
        baseline_options, baseline_stats = generate_joint_options_for_layer(
            edges,
            GRID_COORDS,
            boxes,
            route_config,
            config=joint_config,
        )
        baseline_witnesses = enumerate_max_assignable_witnesses(
            edges,
            baseline_options,
            core_config,
            max_witnesses=max_witnesses,
        )
        witness_summary_rows.append(
            _candidate_row(
                candidate_id,
                edge_hash,
                record_type="MAX_SOLVE_SUMMARY",
                **{
                    key: value
                    for key, value in baseline_witnesses.items()
                    if key != "witnesses"
                },
            )
        )
        for witness in baseline_witnesses.get("witnesses", []):
            witness_rows.append(
                _candidate_row(
                    candidate_id,
                    edge_hash,
                    record_type="MAX_ASSIGNABLE_WITNESS",
                    baseline_max_assignable=baseline_witnesses.get(
                        "maximum_assignable_edge_count", 0
                    ),
                    maximum_proven=baseline_witnesses.get("maximum_proven", False),
                    **witness,
                )
            )

        core = diagnose_joint_unsat_core(edges, baseline_options, core_config)
        core_row = _candidate_row(candidate_id, edge_hash, **core)
        core_rows.append(core_row)
        analysis_edges = _analysis_core_edges(core, baseline_witnesses)
        graph = build_core_conflict_graph(analysis_edges, baseline_options)
        graph_summaries.append(
            _candidate_row(
                candidate_id,
                edge_hash,
                analysis_core_edges=[list(edge) for edge in analysis_edges],
                option_conflict_degree=graph["option_conflict_degree"],
                top_blocking_vertices=graph["top_blocking_vertices"],
                top_blocking_zone_pairs=graph["top_blocking_zone_pairs"],
                conflict_type_histogram=graph["conflict_type_histogram"],
                options_dominated_by_same_resource=graph[
                    "options_dominated_by_same_resource"
                ],
                edges_with_low_compatible_option_count=graph[
                    "edges_with_low_compatible_option_count"
                ],
            )
        )
        pair_rows.extend(
            _candidate_row(candidate_id, edge_hash, **row)
            for row in graph["core_edge_pair_conflicts"]
        )
        resource_rows.extend(
            _candidate_row(candidate_id, edge_hash, **row)
            for row in graph["core_blocking_resources"]
        )
        deficiencies = diagnose_hall_like_deficiencies(
            analysis_edges,
            baseline_options,
            graph,
            core_config,
        )
        hall_rows.extend(
            _candidate_row(candidate_id, edge_hash, **row) for row in deficiencies
        )

        high_conflict_pairs = [
            row["edges"]
            for row in graph["core_edge_pair_conflicts"]
            if float(row.get("conflict_ratio", 0.0)) >= 0.75
        ]
        target_core = _target_core_edges(
            edges,
            analysis_edges,
            baseline_witnesses,
            high_conflict_pairs,
        )
        blocking_vertices = [
            tuple(row["vertex"]) for row in graph["top_blocking_vertices"]
        ]
        blocking_zone_pairs = [
            row["zone_pair"] for row in graph["top_blocking_zone_pairs"]
        ]
        expanded_config = JointAssignmentConfig(
            time_limit_seconds=time_limit_seconds,
            max_skeletons_per_edge=60,
            max_connectors_per_skeleton=12,
            max_joint_options_per_edge=(
                joint_config.max_joint_options_per_edge + max_core_options_per_edge
            ),
        )
        expanded_options: dict[tuple[int, int], Sequence[Any]] = {}
        if target_core:
            expanded_options, _expanded_stats = generate_joint_options_for_layer(
                target_core,
                GRID_COORDS,
                boxes,
                route_config,
                skeleton_hotspots={
                    "hotspot_vertices": [list(point) for point in blocking_vertices],
                    "forbidden_hotspot_vertices": [
                        list(point) for point in blocking_vertices
                    ],
                },
                config=expanded_config,
            )
        targeted = select_targeted_joint_options(
            edges,
            target_core,
            baseline_options,
            expanded_options,
            blocking_vertices=blocking_vertices,
            blocking_zone_pairs=blocking_zone_pairs,
            high_conflict_edge_pairs=high_conflict_pairs,
            coords=GRID_COORDS,
            max_new_options_per_edge=max_core_options_per_edge,
        )
        targeted_rows.extend(
            _candidate_row(candidate_id, edge_hash, **row)
            for row in targeted["targeted_option_records"]
        )

        def detailed_solver(
            selected_options: Mapping[tuple[int, int], Sequence[Any]],
        ) -> Mapping[str, Any]:
            return solve_route_options(
                edges,
                selected_options,
                route_config,
                terminal_boxes=boxes,
                coords=GRID_COORDS,
                include_failure_diagnostics=True,
            )

        guided_result = run_joint_then_detailed(
            edges,
            targeted["guided_options_by_edge"],
            config=joint_config,
            detailed_solver=detailed_solver,
        )
        if guided_result.get("joint_status") in {"OPTIMAL", "FEASIBLE"}:
            guided_max = len(edges)
            guided_unassigned: list[list[int]] = []
            guided_max_status = guided_result.get("joint_status")
            guided_maximum_proven = True
        else:
            guided_witness = enumerate_max_assignable_witnesses(
                edges,
                targeted["guided_options_by_edge"],
                core_config,
                max_witnesses=1,
            )
            guided_max = int(guided_witness.get("maximum_assignable_edge_count", 0))
            guided_unassigned = (
                guided_witness.get("witnesses", [{}])[0].get("unassigned_edges", [])
                if guided_witness.get("witnesses")
                else []
            )
            guided_max_status = guided_witness.get("status")
            guided_maximum_proven = bool(guided_witness.get("maximum_proven", False))
        baseline_unassigned = (
            baseline_witnesses.get("witnesses", [{}])[0].get("unassigned_edges", [])
            if baseline_witnesses.get("witnesses")
            else []
        )
        guided_row = _candidate_row(
            candidate_id,
            edge_hash,
            edge_count=len(edges),
            baseline_joint_status=_baseline_joint_status(
                baseline_witnesses,
                edge_count=len(edges),
            ),
            guided_joint_status=guided_result.get("joint_status"),
            baseline_max_assignable=int(
                baseline_witnesses.get("maximum_assignable_edge_count", 0)
            ),
            baseline_maximum_proven=bool(
                baseline_witnesses.get("maximum_proven", False)
            ),
            guided_max_assignable=guided_max,
            guided_max_assignable_status=guided_max_status,
            guided_maximum_proven=guided_maximum_proven,
            baseline_unassigned_edges=baseline_unassigned,
            guided_unassigned_edges=guided_unassigned,
            joint_feasible_improved=guided_result.get("joint_status")
            in {"OPTIMAL", "FEASIBLE"},
            baseline_joint_option_count=sum(
                len(baseline_options.get(edge, [])) for edge in edges
            ),
            guided_joint_option_count=sum(
                len(targeted["guided_options_by_edge"].get(edge, [])) for edge in edges
            ),
            baseline_zero_option_edges=[
                row["edge"]
                for row in baseline_stats
                if int(row.get("joint_option_count", 0) or 0) == 0
            ],
            analysis_core_edges=[list(edge) for edge in analysis_edges],
            target_core_edges=[list(edge) for edge in target_core],
            core_edges_with_new_options=targeted["core_edges_with_new_options"],
            core_edges_without_new_options=targeted["core_edges_without_new_options"],
            targeted_options_generated=targeted["targeted_options_generated"],
            targeted_options_legal=targeted["targeted_options_legal"],
            targeted_options_novel=targeted["targeted_options_novel"],
            targeted_options_duplicate=targeted["targeted_options_duplicate"],
            **_public_joint_result(guided_result),
        )
        guided_rows.append(guided_row)
        if guided_result.get("full_detailed_tested"):
            detailed = guided_result.get("detailed_result", {})
            verify_report = detailed.get("verify_report")
            strict_legal = bool(
                guided_result.get("full_detailed_status") in {"OPTIMAL", "FEASIBLE"}
                and isinstance(verify_report, Mapping)
                and verify_report.get("is_legal") is True
                and guided_result.get("strict_verify_is_legal") is True
            )
            detailed_row = _candidate_row(
                candidate_id,
                edge_hash,
                joint_status=guided_result.get("joint_status"),
                full_detailed_status=guided_result.get("full_detailed_status"),
                strict_verifier_invoked=isinstance(verify_report, Mapping),
                strict_verify_is_legal=strict_legal,
                verify_report=verify_report if isinstance(verify_report, Mapping) else {},
                solve_time=detailed.get("solve_time", 0.0),
            )
            detailed_rows.append(detailed_row)
            if detailed_row["strict_verify_is_legal"]:
                legal_rows.append(
                    {
                        **detailed_row,
                        "edge_list": [list(edge) for edge in edges],
                        "selected_joint_options": guided_result.get(
                            "selected_joint_options", []
                        ),
                    }
                )

    _write_jsonl(paths["witnesses"], [*witness_summary_rows, *witness_rows])
    _write_jsonl(paths["cores"], core_rows)
    _write_jsonl(paths["pair_conflicts"], pair_rows)
    _write_jsonl(paths["blocking_resources"], resource_rows)
    _write_jsonl(paths["hall"], hall_rows)
    _write_jsonl(paths["targeted"], targeted_rows)
    _write_jsonl(paths["guided"], guided_rows)
    _write_jsonl(paths["detailed"], detailed_rows)
    _write_jsonl(paths["legal"], legal_rows)
    _write_json(paths["graph_summary"], {"candidate_graphs": graph_summaries})

    summary = build_summary(
        candidates=candidates,
        baseline_checkpoint=checkpoint,
        witness_summary_rows=witness_summary_rows,
        witness_rows=witness_rows,
        core_rows=core_rows,
        graph_summaries=graph_summaries,
        targeted_rows=targeted_rows,
        guided_rows=guided_rows,
        detailed_rows=detailed_rows,
        legal_rows=legal_rows,
    )
    summary["calibration_gate_passed"] = True
    return _finalize_output(summary, run_metadata, paths)


def build_summary(
    *,
    candidates: Sequence[Mapping[str, Any]],
    baseline_checkpoint: Mapping[str, Any],
    witness_summary_rows: Sequence[Mapping[str, Any]],
    witness_rows: Sequence[Mapping[str, Any]],
    core_rows: Sequence[Mapping[str, Any]],
    graph_summaries: Sequence[Mapping[str, Any]],
    targeted_rows: Sequence[Mapping[str, Any]],
    guided_rows: Sequence[Mapping[str, Any]],
    detailed_rows: Sequence[Mapping[str, Any]],
    legal_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    baseline_max = {
        str(row.get("candidate_id")): int(row.get("baseline_max_assignable", 0))
        for row in guided_rows
    }
    guided_max = {
        str(row.get("candidate_id")): int(row.get("guided_max_assignable", 0))
        for row in guided_rows
    }
    baseline_max_by_hash = {
        str(row.get("edge_set_hash")): int(row.get("baseline_max_assignable", 0))
        for row in guided_rows
    }
    guided_max_by_hash = {
        str(row.get("edge_set_hash")): int(row.get("guided_max_assignable", 0))
        for row in guided_rows
    }
    maximum_proven = {
        str(row.get("candidate_id")): bool(row.get("maximum_proven", False))
        for row in witness_summary_rows
    }
    maximum_proven_by_hash = {
        str(row.get("edge_set_hash")): bool(row.get("maximum_proven", False))
        for row in witness_summary_rows
    }
    witness_enumeration_status = {
        str(row.get("candidate_id")): str(
            row.get("witness_enumeration_status", "UNKNOWN")
        )
        for row in witness_summary_rows
    }
    core_sizes = {
        str(row.get("candidate_id")): int(row.get("unsat_core_size", 0))
        for row in core_rows
    }
    always_unassigned: dict[str, list[list[int]]] = {}
    frequent_unassigned: dict[str, list[dict[str, Any]]] = {}
    occasional_unassigned: dict[str, list[dict[str, Any]]] = {}
    distinct_unassigned_sets: dict[str, list[list[list[int]]]] = {}
    witness_counts: dict[str, int] = {}
    for candidate in candidates:
        candidate_id = str(candidate.get("candidate_id"))
        candidate_witnesses = [
            row for row in witness_rows if str(row.get("candidate_id")) == candidate_id
        ]
        counts: Counter[tuple[int, int]] = Counter(
            tuple(edge)
            for row in candidate_witnesses
            for edge in row.get("unassigned_edges", [])
        )
        witness_count = len(candidate_witnesses)
        witness_counts[candidate_id] = witness_count
        always_unassigned[candidate_id] = [
            list(edge)
            for edge, count in sorted(counts.items())
            if witness_count and count == witness_count
        ]
        threshold = math.ceil(witness_count / 2) if witness_count else 0
        frequent_unassigned[candidate_id] = [
            {"edge": list(edge), "count": count, "ratio": count / witness_count}
            for edge, count in sorted(counts.items())
            if threshold <= count < witness_count
        ] if witness_count else []
        occasional_unassigned[candidate_id] = [
            {"edge": list(edge), "count": count, "ratio": count / witness_count}
            for edge, count in sorted(counts.items())
            if 0 < count < threshold
        ] if witness_count else []
        distinct_unassigned_sets[candidate_id] = [
            [list(edge) for edge in item]
            for item in sorted(
                {
                    tuple(sorted(_normalize_edge(edge) for edge in row.get("unassigned_edges", [])))
                    for row in candidate_witnesses
                }
            )
        ]
    zone_counts: Counter[tuple[str, ...]] = Counter()
    vertex_counts: Counter[tuple[int, int]] = Counter()
    for graph in graph_summaries:
        for row in graph.get("top_blocking_zone_pairs", []):
            zone_counts[tuple(row.get("zone_pair", []))] += int(row.get("count", 0))
        for row in graph.get("top_blocking_vertices", []):
            vertex_counts[tuple(row.get("vertex", []))] += int(row.get("count", 0))
    selected_targeted = [
        row for row in targeted_rows if row.get("selected_for_guided_pool")
    ]
    core_with_new = {
        str(row.get("candidate_id")): row.get("core_edges_with_new_options", [])
        for row in guided_rows
    }
    core_without_new = {
        str(row.get("candidate_id")): row.get("core_edges_without_new_options", [])
        for row in guided_rows
    }
    small_core_found = any(0 < size <= 12 for size in core_sizes.values())
    conclusion, action = classify_core_guidance_conclusion(
        strict_legal_count=len(legal_rows),
        joint_feasible_count=sum(
            1
            for row in guided_rows
            if row.get("guided_joint_status") in {"OPTIMAL", "FEASIBLE"}
        ),
        baseline_max_assignable=baseline_max_by_hash,
        guided_max_assignable=guided_max_by_hash,
        baseline_maximum_proven=maximum_proven_by_hash,
        baseline_checkpoint_bounds=baseline_checkpoint.get(
            "maximum_by_edge_set_hash", {}
        ),
        targeted_options_novel=len(selected_targeted),
        small_core_found=small_core_found,
    )
    return {
        "diagnosed_candidate_count": len(guided_rows),
        "baseline_checkpoint": dict(baseline_checkpoint),
        "baseline_max_assignable_by_candidate": baseline_max,
        "baseline_maximum_proven_by_candidate": maximum_proven,
        "witness_enumeration_status_by_candidate": witness_enumeration_status,
        "unsat_core_size_by_candidate": core_sizes,
        "always_unassigned_edges": always_unassigned,
        "frequently_unassigned_edges": frequent_unassigned,
        "occasionally_unassigned_edges": occasional_unassigned,
        "distinct_unassigned_edge_sets": distinct_unassigned_sets,
        "assignment_witness_count_by_candidate": witness_counts,
        "assignment_witness_count": len(witness_rows),
        "top_blocking_zone_pairs": [
            {"zone_pair": list(pair), "count": count}
            for pair, count in zone_counts.most_common(20)
        ],
        "top_blocking_vertices": [
            {"vertex": list(vertex), "count": count}
            for vertex, count in vertex_counts.most_common(20)
        ],
        "targeted_options_generated": sum(
            int(row.get("targeted_options_generated", 0)) for row in guided_rows
        ),
        "targeted_options_legal": sum(
            int(row.get("targeted_options_legal", 0)) for row in guided_rows
        ),
        "targeted_options_novel": len(selected_targeted),
        "targeted_options_duplicate": sum(
            1 for row in targeted_rows if row.get("duplicate_joint_resource_hash")
        ),
        "core_edges_with_new_options": core_with_new,
        "core_edges_without_new_options": core_without_new,
        "guided_max_assignable_by_candidate": guided_max,
        "joint_feasible_count": sum(
            1
            for row in guided_rows
            if row.get("guided_joint_status") in {"OPTIMAL", "FEASIBLE"}
        ),
        "full_detailed_tested_count": len(detailed_rows),
        "strict_legal_count": len(legal_rows),
        "main_bottleneck_conclusion": conclusion,
        "recommended_next_action": action,
    }


def classify_core_guidance_conclusion(
    *,
    strict_legal_count: int,
    joint_feasible_count: int,
    baseline_max_assignable: Mapping[str, int],
    guided_max_assignable: Mapping[str, int],
    baseline_maximum_proven: Mapping[str, bool] | None = None,
    baseline_checkpoint_bounds: Mapping[str, int] | None = None,
    targeted_options_novel: int,
    small_core_found: bool,
) -> tuple[str, str]:
    if strict_legal_count:
        return (
            "JCORE6: NEW_STRICT_LEGAL_LAYER_FOUND",
            "Add the strict-verified layer to the legal pool and preserve its guided options.",
        )
    if joint_feasible_count:
        return (
            "JCORE5: JOINT_ASSIGNMENT_FEASIBLE_AFTER_CORE_GUIDANCE",
            "Inspect the bounded detailed result; strict verification remains the legal gate.",
        )
    proven = baseline_maximum_proven or {}
    checkpoint_bounds = baseline_checkpoint_bounds or {}
    improved = False
    for key in set(baseline_max_assignable) | set(guided_max_assignable):
        if proven.get(key, False):
            baseline_bound = int(baseline_max_assignable.get(key, 0))
        elif key in checkpoint_bounds:
            baseline_bound = int(checkpoint_bounds[key])
        else:
            continue
        if int(guided_max_assignable.get(key, 0)) > baseline_bound:
            improved = True
            break
    if improved:
        return (
            "JCORE4: CONFLICT_CORE_PARTIALLY_RELIEVED",
            "Iterate only on the remaining core edges and newly exposed blocking resources.",
        )
    if not small_core_found:
        return (
            "JCORE1: DIFFUSE_GLOBAL_CONFLICT",
            "Treat the conflict as globally distributed; do not blindly expand all edge palettes.",
        )
    if targeted_options_novel <= 0:
        return (
            "JCORE2: JOINT_OPTION_PALETTE_STRUCTURALLY_LIMITED",
            "Add genuinely different core-edge skeleton/connector resource patterns.",
        )
    return (
        "JCORE3: TARGETED_OPTIONS_INSUFFICIENT",
        "Use the remaining core pair ratios and Hall-like deficiencies for the next bounded change.",
    )


def _analysis_core_edges(
    core: Mapping[str, Any],
    witnesses: Mapping[str, Any],
) -> list[tuple[int, int]]:
    for key in ("shrunk_unsat_core_edges", "raw_unsat_core_edges"):
        values = [_normalize_edge(edge) for edge in core.get(key, [])]
        if values:
            return sorted(set(values))
    if not witnesses.get("maximum_proven", False):
        return []
    values = {
        _normalize_edge(edge)
        for witness in witnesses.get("witnesses", [])
        for edge in witness.get("unassigned_edges", [])
    }
    return sorted(values)


def _target_core_edges(
    layer_edges: Sequence[tuple[int, int]],
    analysis_edges: Sequence[tuple[int, int]],
    witnesses: Mapping[str, Any],
    high_conflict_pairs: Sequence[Sequence[Sequence[int]]],
) -> list[tuple[int, int]]:
    layer = set(layer_edges)
    result = set(analysis_edges)
    if witnesses.get("maximum_proven", False):
        result.update(
            _normalize_edge(edge) for edge in witnesses.get("always_unassigned_edges", [])
        )
        result.update(
            _normalize_edge(item["edge"])
            for item in witnesses.get("frequently_unassigned_edges", [])
        )
    for pair in high_conflict_pairs:
        result.update(_normalize_edge(edge) for edge in pair)
    return sorted(result & layer)


def _baseline_checkpoint_status(
    summary: Mapping[str, Any],
    *,
    expected_candidate_hashes: Sequence[str],
) -> dict[str, Any]:
    max_assignable = int(summary.get("best_joint_max_assignable_edge_count", 0) or 0)
    average_assignable = float(
        summary.get("average_joint_max_assignable_edge_count", 0.0) or 0.0
    )
    diagnosed = int(summary.get("diagnosed_candidate_count", 0) or 0)
    nonzero_options = int(summary.get("joint_option_candidate_count", 0) or 0) > 0
    no_timeout = int(summary.get("joint_timeout_count", 0) or 0) == 0
    jointly_infeasible = int(summary.get("joint_infeasible_count", 0) or 0) == 2
    no_zero_option_candidates = int(
        summary.get("candidates_with_zero_joint_option_edges", 0) or 0
    ) == 0
    checkpoint_hashes = [
        str(item) for item in summary.get("selected_candidate_hashes", [])
    ]
    expected_hashes = [str(item) for item in expected_candidate_hashes]
    candidate_hashes_match = bool(
        len(expected_hashes) == 2
        and len(checkpoint_hashes) == 2
        and set(expected_hashes) == set(checkpoint_hashes)
    )
    confirmed = bool(
        diagnosed == 2
        and max_assignable == 26
        and average_assignable == 26.0
        and nonzero_options
        and no_timeout
        and jointly_infeasible
        and no_zero_option_candidates
        and candidate_hashes_match
    )
    return {
        "confirmed": confirmed,
        "diagnosed_candidate_count": diagnosed,
        "best_joint_max_assignable_edge_count": max_assignable,
        "average_joint_max_assignable_edge_count": average_assignable,
        "joint_option_candidate_count": int(
            summary.get("joint_option_candidate_count", 0) or 0
        ),
        "joint_timeout_count": int(summary.get("joint_timeout_count", 0) or 0),
        "joint_infeasible_count": int(summary.get("joint_infeasible_count", 0) or 0),
        "candidates_with_zero_joint_option_edges": int(
            summary.get("candidates_with_zero_joint_option_edges", 0) or 0
        ),
        "selected_candidate_hashes": checkpoint_hashes,
        "expected_candidate_hashes": expected_hashes,
        "candidate_hashes_match": candidate_hashes_match,
        "maximum_by_edge_set_hash": (
            {edge_hash: 26 for edge_hash in checkpoint_hashes} if confirmed else {}
        ),
    }


def _baseline_joint_status(
    witnesses: Mapping[str, Any],
    *,
    edge_count: int,
) -> str:
    maximum = int(witnesses.get("maximum_assignable_edge_count", 0) or 0)
    if maximum >= edge_count:
        return "FEASIBLE"
    if witnesses.get("maximum_proven", False):
        return "INFEASIBLE"
    status = str(witnesses.get("status", "UNKNOWN"))
    return "UNKNOWN_MAX_NOT_PROVEN" if status in {"FEASIBLE", "UNKNOWN"} else status


def _empty_summary(
    *,
    calibration_gate_passed: bool,
    baseline_checkpoint: Mapping[str, Any],
    conclusion: str,
    action: str,
) -> dict[str, Any]:
    return {
        "diagnosed_candidate_count": 0,
        "calibration_gate_passed": calibration_gate_passed,
        "baseline_checkpoint": dict(baseline_checkpoint),
        "baseline_max_assignable_by_candidate": {},
        "baseline_maximum_proven_by_candidate": {},
        "witness_enumeration_status_by_candidate": {},
        "unsat_core_size_by_candidate": {},
        "always_unassigned_edges": {},
        "frequently_unassigned_edges": {},
        "occasionally_unassigned_edges": {},
        "distinct_unassigned_edge_sets": {},
        "assignment_witness_count_by_candidate": {},
        "assignment_witness_count": 0,
        "top_blocking_zone_pairs": [],
        "top_blocking_vertices": [],
        "targeted_options_generated": 0,
        "targeted_options_legal": 0,
        "targeted_options_novel": 0,
        "targeted_options_duplicate": 0,
        "core_edges_with_new_options": {},
        "core_edges_without_new_options": {},
        "guided_max_assignable_by_candidate": {},
        "joint_feasible_count": 0,
        "full_detailed_tested_count": 0,
        "strict_legal_count": 0,
        "main_bottleneck_conclusion": conclusion,
        "recommended_next_action": action,
    }


def _candidate_row(candidate_id: Any, edge_hash: Any, **values: Any) -> dict[str, Any]:
    return {"candidate_id": candidate_id, "edge_set_hash": edge_hash, **values}


def _public_joint_result(result: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in result.items()
        if not key.startswith("_") and key != "detailed_result"
    }


def _output_paths(output: Path) -> dict[str, Path]:
    return {
        "summary": output / "summary.json",
        "run_metadata": output / "run_metadata.json",
        "graph_summary": output / "joint_conflict_graph_summary.json",
        "witnesses": output / "max_assignable_witnesses.jsonl",
        "cores": output / "joint_unsat_cores.jsonl",
        "pair_conflicts": output / "core_edge_pair_conflicts.jsonl",
        "blocking_resources": output / "core_blocking_resources.jsonl",
        "hall": output / "hall_like_deficiencies.jsonl",
        "targeted": output / "targeted_joint_options.jsonl",
        "guided": output / "guided_joint_trials.jsonl",
        "detailed": output / "detailed_trials.jsonl",
        "legal": output / "legal_layers.jsonl",
    }


def _finalize_output(
    summary: dict[str, Any],
    run_metadata: dict[str, Any],
    paths: Mapping[str, Path],
) -> dict[str, Any]:
    finalized = finalize_run_metadata(run_metadata)
    summary.update(finalized)
    write_run_metadata(paths["run_metadata"], finalized)
    _write_json(paths["summary"], summary)
    print(json.dumps(summary, indent=2, default=_json_default))
    return summary


def _read_json(path: str | Path) -> dict[str, Any]:
    file_path = Path(path)
    return json.loads(file_path.read_text(encoding="utf-8")) if file_path.exists() else {}


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=2, default=_json_default), encoding="utf-8")


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, default=_json_default) + "\n")


def _json_default(value: Any) -> Any:
    if isinstance(value, (set, frozenset, tuple)):
        return list(value)
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "to_json"):
        return value.to_json()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _normalize_edge(edge: Sequence[int]) -> tuple[int, int]:
    left, right = int(edge[0]), int(edge[1])
    return (left, right) if left <= right else (right, left)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Bounded Stage 6D.8 conflict-core-guided joint option diagnosis."
    )
    parser.add_argument("--macro-feasible-file", type=Path, default=DEFAULT_MACRO)
    parser.add_argument(
        "--actual-derived-template-file",
        "--template-file",
        dest="template_file",
        type=Path,
        default=DEFAULT_TEMPLATES,
    )
    parser.add_argument(
        "--calibration-summary-file", type=Path, default=DEFAULT_CALIBRATION
    )
    parser.add_argument("--baseline-summary-file", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--candidate-count", type=int, default=2)
    parser.add_argument("--max-witnesses", type=int, default=10)
    parser.add_argument("--max-core-options-per-edge", type=int, default=40)
    parser.add_argument("--time-limit-seconds", type=float, default=20.0)
    parser.add_argument("--max-routes-per-edge", type=int, default=200)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args(argv)


def main(args: argparse.Namespace | None = None) -> dict[str, Any]:
    parsed = args or parse_args()
    return run_diagnosis(
        macro_feasible_file=parsed.macro_feasible_file,
        template_file=parsed.template_file,
        calibration_summary_file=parsed.calibration_summary_file,
        baseline_summary_file=parsed.baseline_summary_file,
        output_dir=parsed.output_dir,
        candidate_count=min(2, int(parsed.candidate_count)),
        max_witnesses=max(1, int(parsed.max_witnesses)),
        max_core_options_per_edge=max(0, int(parsed.max_core_options_per_edge)),
        time_limit_seconds=max(0.01, float(parsed.time_limit_seconds)),
        max_routes_per_edge=max(1, int(parsed.max_routes_per_edge)),
    )


if __name__ == "__main__":
    main()
