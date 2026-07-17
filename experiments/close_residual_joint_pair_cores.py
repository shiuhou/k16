from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import route_actual_derived_macro_feasible_candidates as macro_routing  # noqa: E402
from k16_router.cpsat_router import solve_route_options  # noqa: E402
from k16_router.joint_conflict_core import (  # noqa: E402
    ConflictCoreConfig,
    diagnose_joint_unsat_core,
    select_targeted_joint_options,
)
from k16_router.joint_pair_core_closure import (  # noqa: E402
    MAX_SHARED_GUIDED_ADDITIONS_PER_EDGE,
    PairCoreClosureConfig,
    analyze_diagonal_hypothesis,
    canonical_option_fingerprint,
    classify_pair_closure_conclusion,
    confirm_pair_with_cp_sat,
    curate_shared_guided_cap,
    derive_disjoint_k4_groups,
    derive_geometric_diagonal_pairs,
    enumerate_guided_witnesses,
    exact_edge_pair_compatibility,
    file_identity,
    generate_witness_conditioned_pair_bundles,
    load_guided_pool_checkpoint,
    materialize_witness_selection,
    normalize_edge,
    replay_witness,
    scan_all_edge_pairs,
    sha256_file,
    solve_result_fields,
    source_fingerprint,
    write_guided_pool_checkpoint,
)
from k16_router.joint_skeleton_connector_assignment import (  # noqa: E402
    JointAssignmentConfig,
    JointRouteMacroOption,
    detailed_route_options_from_joint_assignment,
    generate_joint_options_for_layer,
)
from k16_router.problem import GRID_COORDS  # noqa: E402
from k16_router.terminal import build_terminal_boxes  # noqa: E402

DEFAULT_STAGE6D8 = ROOT / "outputs/legal_layer_pool/joint_conflict_core"
DEFAULT_OUTPUT = ROOT / "outputs/legal_layer_pool/joint_pair_core_closure_v1"
CODE_PATH_VERSION = "stage6d9-residual-joint-pair-core-closure-v1"
REQUIRED_OUTPUTS = (
    "run_manifest.json",
    "summary.json",
    "guided_pool_checkpoint.jsonl",
    "guided_witnesses.jsonl",
    "edge_pair_compatibility.jsonl",
    "residual_pair_cores.jsonl",
    "pair_repair_bundles.jsonl",
    "option_retention.jsonl",
    "post_expansion_witnesses.jsonl",
)
GATED_OUTPUTS = (
    "joint_30_assignments.jsonl",
    "detailed_solutions.jsonl",
    "strict_verifier_reports.jsonl",
    "strict_legal_layers.jsonl",
)


def run_pair_core_closure(
    *,
    stage6d8_dir: str | Path = DEFAULT_STAGE6D8,
    candidate_count: int = 2,
    max_edge_set_witnesses: int = 20,
    max_option_witnesses_per_edge_set: int = 2,
    max_anchor_witnesses_per_pair: int = 6,
    max_pair_bundles_per_pair: int = 80,
    max_guided_options_per_edge: int = 40,
    time_limit_seconds: float = 30.0,
    random_seed: int = 0,
    output_dir: str | Path = DEFAULT_OUTPUT,
    smoke: bool = False,
) -> dict[str, Any]:
    if smoke:
        return _run_smoke(output_dir)
    d8_dir = Path(stage6d8_dir)
    output = _prepare_output(output_dir)
    paths = {name: output / name for name in (*REQUIRED_OUTPUTS, *GATED_OUTPUTS)}
    d8_summary_path = d8_dir / "summary.json"
    d8_metadata_path = d8_dir / "run_metadata.json"
    d8_summary = _read_json(d8_summary_path)
    d8_metadata = _read_json(d8_metadata_path)
    if not d8_summary or not d8_metadata.get("run_complete"):
        return _stop_before_candidates(
            output,
            paths,
            "GUIDED_REPLAY_INPUT_MISSING",
            "Stage 6D.8 summary/run metadata is missing or incomplete.",
        )

    cfg = PairCoreClosureConfig(
        time_limit_seconds=float(time_limit_seconds),
        random_seed=int(random_seed),
        max_edge_set_witnesses=int(max_edge_set_witnesses),
        max_option_witnesses_per_edge_set=int(max_option_witnesses_per_edge_set),
        max_anchor_witnesses_per_pair=int(max_anchor_witnesses_per_pair),
        max_pair_bundles_per_pair=int(max_pair_bundles_per_pair),
        max_guided_options_per_edge=int(max_guided_options_per_edge),
    )
    if not 0 <= cfg.max_guided_options_per_edge <= MAX_SHARED_GUIDED_ADDITIONS_PER_EDGE:
        raise ValueError(
            "--max-guided-options-per-edge must be between 0 and 40; "
            "Stage 6D.8 and Stage 6D.9 share this total addition cap."
        )
    macro_file = _resolve_input_path(d8_metadata.get("macro_feasible_file"), ROOT)
    template_file = _resolve_input_path(d8_metadata.get("template_file"), ROOT)
    if not macro_file.is_file() or not template_file.is_file():
        return _stop_before_candidates(
            output,
            paths,
            "GUIDED_REPLAY_INPUT_MISSING",
            "The Stage 6D.8 macro candidate or template file is missing.",
        )
    guided_rows = _read_jsonl(d8_dir / "guided_joint_trials.jsonl")
    guided_rows = sorted(guided_rows, key=lambda row: int(row.get("candidate_id", 0)))
    guided_rows = guided_rows[: min(2, max(0, int(candidate_count)))]
    candidate_by_hash = {
        str(row.get("edge_set_hash")): row for row in _read_jsonl(macro_file)
    }
    candidates = [
        candidate_by_hash[str(row.get("edge_set_hash"))]
        for row in guided_rows
        if str(row.get("edge_set_hash")) in candidate_by_hash
    ]
    manifest = _build_manifest(
        d8_dir=d8_dir,
        d8_summary_path=d8_summary_path,
        d8_metadata=d8_metadata,
        template_file=template_file,
        macro_file=macro_file,
        candidates=candidates,
        config=cfg,
    )
    _write_json(paths["run_manifest.json"], manifest)
    if len(candidates) != len(guided_rows):
        return _finalize_stopped_summary(
            paths,
            manifest,
            "GUIDED_REPLAY_CANDIDATE_BINDING_FAILED",
            "Candidate edge-set hashes from Stage 6D.8 were not found in the macro input.",
        )

    d8_targeted_rows = _read_jsonl(d8_dir / "targeted_joint_options.jsonl")
    d8_graph_rows = _read_json(d8_dir / "joint_conflict_graph_summary.json").get(
        "candidate_graphs", []
    )
    d8_pair_rows = _read_jsonl(d8_dir / "core_edge_pair_conflicts.jsonl")
    d8_checkpoint = d8_dir / "guided_pool_checkpoint.jsonl"
    route_config = macro_routing.build_actual_derived_routing_config(
        time_limit_per_layer=float(d8_metadata.get("time_limit_seconds", 20.0)),
        max_routes_per_edge=int(d8_metadata.get("max_routes_per_edge", 200)),
        template_file=template_file,
        skeleton_constrained_routing=True,
    )
    joint_config = JointAssignmentConfig(
        time_limit_seconds=float(time_limit_seconds), random_seed=int(random_seed)
    )
    core_config = ConflictCoreConfig(
        time_limit_seconds=float(time_limit_seconds),
        max_witnesses=int(max_edge_set_witnesses),
        max_core_options_per_edge=int(max_guided_options_per_edge),
        random_seed=int(random_seed),
    )

    all_checkpoint_rows_written = 0
    witness_rows: list[dict[str, Any]] = []
    pair_scan_rows: list[dict[str, Any]] = []
    residual_rows: list[dict[str, Any]] = []
    bundle_rows: list[dict[str, Any]] = []
    retention_rows: list[dict[str, Any]] = []
    post_witness_rows: list[dict[str, Any]] = []
    joint30_rows: list[dict[str, Any]] = []
    detailed_rows: list[dict[str, Any]] = []
    verifier_rows: list[dict[str, Any]] = []
    legal_rows: list[dict[str, Any]] = []
    candidate_summaries: list[dict[str, Any]] = []
    replay_regressions = 0
    correctness_mismatches = 0
    fatal_conclusion = ""
    fatal_action = ""

    for candidate, d8_guided in zip(candidates, guided_rows):
        candidate_id = candidate.get("candidate_id")
        edge_hash = str(candidate.get("edge_set_hash"))
        edges = [normalize_edge(edge) for edge in candidate.get("edge_list", [])]
        boxes = build_terminal_boxes(GRID_COORDS, edges, route_config)
        baseline_options, _baseline_stats = generate_joint_options_for_layer(
            edges, GRID_COORDS, boxes, route_config, config=joint_config
        )
        reconstruction = _reconstruct_stage6d8_pool(
            candidate=candidate,
            d8_guided=d8_guided,
            d8_targeted_rows=d8_targeted_rows,
            d8_graph_rows=d8_graph_rows,
            d8_pair_rows=d8_pair_rows,
            baseline_options=baseline_options,
            boxes=boxes,
            route_config=route_config,
            joint_config=joint_config,
            d8_checkpoint=d8_checkpoint,
            expected_checkpoint_binding={
                "stage6d8_run_id": manifest["stage6d8_binding"]["run_id"],
                "stage6d8_summary_sha256": manifest["stage6d8_binding"][
                    "summary_sha256"
                ],
                "candidate_edge_set_hash": edge_hash,
                "generation_parameters": manifest["stage6d8_binding"][
                    "generation_parameters"
                ],
                "template_sha256": manifest["template_identity"]["sha256"],
                "source_fingerprint_sha256": manifest["source_fingerprint"][
                    "sha256"
                ],
                "current_git_state": manifest["current_git_state"],
            },
            max_guided_options_per_edge=max_guided_options_per_edge,
        )
        guided_options = reconstruction["guided_options_by_edge"]
        guided_pool_fingerprint = _pool_fingerprint(guided_options)
        replay = enumerate_guided_witnesses(edges, guided_options, cfg)
        replay_fields = solve_result_fields(replay, edge_count=len(edges))
        d8_lower_bound = int(d8_guided.get("guided_max_assignable", 27) or 27)
        replay_ok = (
            int(replay.get("maximum_assignable_edge_count", 0)) >= d8_lower_bound
            and reconstruction["fingerprint_match"]
        )
        if not replay_ok:
            replay_regressions += 1
            candidate_summaries.append(
                {
                    "candidate_id": candidate_id,
                    "edge_set_hash": edge_hash,
                    "stage6d8_replay_status": "GUIDED_REPLAY_REGRESSION",
                    "stage6d8_recorded_lower_bound": d8_lower_bound,
                    "reconstructed_fingerprint_match": reconstruction[
                        "fingerprint_match"
                    ],
                    "guided_pool_fingerprint": guided_pool_fingerprint,
                    "main_bottleneck_conclusion": "GUIDED_REPLAY_REGRESSION",
                    "recommended_next_action": "Restore the exact Stage 6D.8 guided pool identity before continuing.",
                    **replay_fields,
                }
            )
            fatal_conclusion = "GUIDED_REPLAY_REGRESSION"
            fatal_action = "Restore the exact Stage 6D.8 guided pool identity before continuing."
            break

        protected_witness = (replay.get("witnesses") or [{}])[0]
        protected_fingerprints = set(
            protected_witness.get("selected_option_fingerprints", {}).values()
        )
        all_checkpoint_rows_written += write_guided_pool_checkpoint(
            paths["guided_pool_checkpoint.jsonl"],
            candidate_id=candidate_id,
            edge_set_hash=edge_hash,
            options_by_edge=guided_options,
            base_options_by_edge=baseline_options,
            protected_fingerprints=protected_fingerprints,
            checkpoint_binding={
                "stage6d8_run_id": manifest["stage6d8_binding"]["run_id"],
                "stage6d8_summary_sha256": manifest["stage6d8_binding"][
                    "summary_sha256"
                ],
                "candidate_edge_set_hash": edge_hash,
                "generation_parameters": manifest["stage6d8_binding"][
                    "generation_parameters"
                ],
                "template_sha256": manifest["template_identity"]["sha256"],
                "source_fingerprint_sha256": manifest["source_fingerprint"][
                    "sha256"
                ],
                "current_git_state": manifest["current_git_state"],
            },
            append=all_checkpoint_rows_written > 0,
        )
        for witness in replay.get("witnesses", []):
            witness_rows.append(
                _candidate_row(candidate_id, edge_hash, **witness)
            )

        base_pairs = scan_all_edge_pairs(edges, baseline_options)
        guided_pairs = scan_all_edge_pairs(edges, guided_options)
        for phase, rows in (("BASE", base_pairs), ("GUIDED", guided_pairs)):
            pair_scan_rows.extend(
                _candidate_row(candidate_id, edge_hash, phase=phase, **row)
                for row in rows
            )
        confirmed_pairs: list[dict[str, Any]] = []
        for pair in guided_pairs:
            if not pair["zero_compatible"]:
                continue
            confirmation = confirm_pair_with_cp_sat(pair, guided_options, core_config)
            confirmation["record_type"] = "RESIDUAL_ZERO_COMPATIBLE_PAIR"
            confirmation["candidate_id"] = candidate_id
            confirmation["edge_set_hash"] = edge_hash
            confirmed_pairs.append(confirmation)
            if confirmation["helper_solver_mismatch"]:
                correctness_mismatches += 1
        if correctness_mismatches:
            residual_rows.extend(confirmed_pairs)
            candidate_summaries.append(
                {
                    "candidate_id": candidate_id,
                    "edge_set_hash": edge_hash,
                    "stage6d8_replay_status": "REPLAY_OK",
                    "pair_scan_status": "PAIR_HELPER_CP_SAT_MISMATCH",
                    "main_bottleneck_conclusion": "PAIR_HELPER_CP_SAT_CORRECTNESS_MISMATCH",
                    "recommended_next_action": "Fix resource-semantic parity before any generation experiment.",
                    **replay_fields,
                }
            )
            fatal_conclusion = "PAIR_HELPER_CP_SAT_CORRECTNESS_MISMATCH"
            fatal_action = "Fix resource-semantic parity before any generation experiment."
            break

        guided_core = diagnose_joint_unsat_core(edges, guided_options, core_config)
        groups = derive_disjoint_k4_groups(edges, GRID_COORDS)
        diagonals = derive_geometric_diagonal_pairs(edges, GRID_COORDS, groups=groups)
        diagonal_rows = analyze_diagonal_hypothesis(
            diagonals,
            base_pairs,
            guided_pairs,
            replay.get("witnesses", []),
            guided_core.get("shrunk_unsat_core_edges", []),
        )
        diagonal_signatures = {
            tuple(sorted(normalize_edge(edge) for edge in row["diagonal_edge_pair"]))
            for row in diagonal_rows
        }
        for row in diagonal_rows:
            residual_rows.append(
                _candidate_row(
                    candidate_id,
                    edge_hash,
                    record_type="GEOMETRIC_DIAGONAL_HYPOTHESIS",
                    k4_groups=[list(group) for group in groups],
                    **row,
                )
            )
        for row in confirmed_pairs:
            signature = tuple(sorted(normalize_edge(edge) for edge in row["edges"]))
            row["is_geometric_k4_diagonal_pair"] = signature in diagonal_signatures
            residual_rows.append(row)

        provider = _make_conditioned_option_provider(
            boxes=boxes,
            route_config=route_config,
            joint_config=joint_config,
            guided_options_by_edge=guided_options,
            max_guided_options_per_edge=max_guided_options_per_edge,
        )
        stage6d9_options: dict[tuple[int, int], list[JointRouteMacroOption]] = defaultdict(list)
        stage6d9_priority: Counter[str] = Counter()
        candidate_bundle_rows: list[dict[str, Any]] = []
        for pair_row in confirmed_pairs:
            if not pair_row.get("exact_two_edge_core_confirmed"):
                continue
            pair = tuple(normalize_edge(edge) for edge in pair_row["edges"])
            result = generate_witness_conditioned_pair_bundles(
                pair,
                replay.get("witnesses", []),
                guided_options,
                cfg,
                option_provider=provider,
            )
            for bundle in result["bundles"]:
                record = _candidate_row(candidate_id, edge_hash, **bundle)
                candidate_bundle_rows.append(record)
                bundle_rows.append(record)
                stage6d9_priority[bundle["left_option_fingerprint"]] += 1
                stage6d9_priority[bundle["right_option_fingerprint"]] += 1
            for edge, options in result["generated_options_by_edge"].items():
                stage6d9_options[normalize_edge(edge)].extend(options)

        protected_bundle_fingerprints: set[str] = set()
        protected_bundle_pairs: set[tuple[tuple[int, int], tuple[int, int]]] = set()
        for bundle in candidate_bundle_rows:
            signature = tuple(
                sorted(normalize_edge(edge) for edge in bundle.get("pair", []))
            )
            if len(signature) != 2 or signature in protected_bundle_pairs:
                bundle["protected_for_shared_cap"] = False
                continue
            protected_bundle_pairs.add(signature)
            protected_bundle_fingerprints.update(
                {
                    str(bundle["left_option_fingerprint"]),
                    str(bundle["right_option_fingerprint"]),
                }
            )
            bundle["protected_for_shared_cap"] = True

        curated = curate_shared_guided_cap(
            edges,
            baseline_options,
            guided_options,
            stage6d9_options,
            max_guided_options_per_edge=max_guided_options_per_edge,
            protected_fingerprints=(
                protected_fingerprints | protected_bundle_fingerprints
            ),
            stage6d9_priority=stage6d9_priority,
        )
        retention_rows.extend(
            _candidate_row(candidate_id, edge_hash, **row)
            for row in curated["option_retention"]
        )
        protected_replay = replay_witness(
            protected_witness, curated["curated_options_by_edge"]
        )
        if not protected_replay["replay_ok"]:
            replay_regressions += 1
            candidate_summaries.append(
                {
                    "candidate_id": candidate_id,
                    "edge_set_hash": edge_hash,
                    "stage6d8_replay_status": "GUIDED_REPLAY_REGRESSION_AFTER_CAP",
                    "protected_witness_replay": protected_replay,
                    "main_bottleneck_conclusion": "GUIDED_REPLAY_REGRESSION",
                    "recommended_next_action": "Restore the protected 27-edge witness before continuing.",
                    **replay_fields,
                }
            )
            fatal_conclusion = "GUIDED_REPLAY_REGRESSION"
            fatal_action = "Restore the protected 27-edge witness before continuing."
            break

        post = enumerate_guided_witnesses(
            edges, curated["curated_options_by_edge"], cfg
        )
        post_fields = solve_result_fields(post, edge_count=len(edges))
        for witness in post.get("witnesses", []):
            post_witness_rows.append(
                _candidate_row(candidate_id, edge_hash, **witness)
            )
        raw_post_max = int(post.get("maximum_assignable_edge_count", 0) or 0)
        before_max = int(replay.get("maximum_assignable_edge_count", 0) or 0)
        if raw_post_max < before_max and (
            post.get("maximum_proven", False) or post.get("status") == "INFEASIBLE"
        ):
            replay_regressions += 1
            candidate_summaries.append(
                {
                    "candidate_id": candidate_id,
                    "edge_set_hash": edge_hash,
                    "stage6d8_replay_status": "GUIDED_REPLAY_REGRESSION_AFTER_CURATION",
                    "protected_witness_replay": protected_replay,
                    "before_expansion": replay_fields,
                    "after_expansion": post_fields,
                    "main_bottleneck_conclusion": "GUIDED_REPLAY_REGRESSION",
                    "recommended_next_action": "Restore the curated pool to at least the Stage 6D.8 lower bound.",
                }
            )
            fatal_conclusion = "GUIDED_REPLAY_REGRESSION"
            fatal_action = "Restore the curated pool to at least the Stage 6D.8 lower bound."
            break
        post_max = max(raw_post_max, before_max)
        if post_max > raw_post_max:
            post_fields.update(
                {
                    "guided_objective_value": float(post_max),
                    "guided_max_assignable_edge_count": post_max,
                    "guided_maximum_proven": False,
                    "guided_timeout": True,
                    "replayed_witness_lower_bound": before_max,
                }
            )

        detailed_status: str | None = None
        strict_legal = False
        joint30_witness = next(
            (
                witness
                for witness in post.get("witnesses", [])
                if int(witness.get("selected_edge_count", 0) or 0) >= len(edges)
            ),
            None,
        )
        joint30_selection = (
            materialize_witness_selection(
                joint30_witness, curated["curated_options_by_edge"]
            )
            if joint30_witness
            else {}
        )
        joint30 = len(joint30_selection) == len(edges)
        if joint30:
            selected_joint_options = [
                joint30_selection[edge].to_json() for edge in sorted(joint30_selection)
            ]
            assignment_artifact = {
                "candidate_id": candidate_id,
                "edge_set_hash": edge_hash,
                "selected_joint_options": selected_joint_options,
            }
            assignment_artifact["assignment_sha256"] = _json_sha256(
                assignment_artifact["selected_joint_options"]
            )
            joint30_rows.append(assignment_artifact)
            detailed = dict(
                solve_route_options(
                    edges,
                    detailed_route_options_from_joint_assignment(
                        list(joint30_selection.values())
                    ),
                    route_config,
                    terminal_boxes=boxes,
                    coords=GRID_COORDS,
                    include_failure_diagnostics=True,
                )
            )
            detailed_status = str(detailed.get("status", "UNKNOWN"))
            detailed_artifact = {
                "candidate_id": candidate_id,
                "edge_set_hash": edge_hash,
                "assignment_sha256": assignment_artifact["assignment_sha256"],
                "status": detailed_status,
                "selected_route_count": int(detailed.get("selected_route_count", 0) or 0),
                "selected_routes": detailed.get("selected_routes", []),
                "selected_resource_summary": detailed.get("selected_resource_summary", {}),
            }
            detailed_artifact["route_artifact_sha256"] = _json_sha256(
                detailed_artifact["selected_routes"]
            )
            detailed_rows.append(detailed_artifact)
            report = detailed.get("verify_report")
            if detailed_status in {"OPTIMAL", "FEASIBLE"} and isinstance(report, Mapping):
                report_row = {
                    "candidate_id": candidate_id,
                    "edge_set_hash": edge_hash,
                    "assignment_sha256": assignment_artifact["assignment_sha256"],
                    "route_artifact_sha256": detailed_artifact[
                        "route_artifact_sha256"
                    ],
                    "strict_verifier_invoked": True,
                    "verify_report": dict(report),
                }
                verifier_rows.append(report_row)
                strict_legal = bool(
                    detailed_status in {"OPTIMAL", "FEASIBLE"}
                    and report.get("is_legal") is True
                )
                if strict_legal:
                    legal_rows.append(
                        {
                            **detailed_artifact,
                            "strict_verify_is_legal": True,
                            "verify_report_sha256": _json_sha256(report),
                        }
                    )

        residual_signatures = {
            tuple(sorted(normalize_edge(edge) for edge in row["edges"]))
            for row in confirmed_pairs
            if row.get("exact_two_edge_core_confirmed")
        }
        diagonal_rejected = bool(residual_signatures - diagonal_signatures)
        pair_confirmation_complete = bool(
            len(guided_pairs) == len(edges) * (len(edges) - 1) // 2
            and all(row.get("confirmation_complete") for row in confirmed_pairs)
        )
        conclusion, action = classify_pair_closure_conclusion(
            diagonal_hypothesis_rejected=diagonal_rejected,
            novel_pair_bundle_count=sum(
                1 for row in bundle_rows if row.get("candidate_id") == candidate_id
            ),
            before_max=before_max,
            after_max=post_max,
            joint_30=joint30,
            detailed_status=detailed_status,
            strict_legal=strict_legal,
        )
        pcore_level = (
            "PCORE5" if strict_legal
            else "PCORE4" if detailed_status in {"OPTIMAL", "FEASIBLE"}
            else "PCORE3" if joint30
            else "PCORE0" if not pair_confirmation_complete
            else "PCORE2" if post_max > before_max
            else "PCORE1"
        )
        if not pair_confirmation_complete and not joint30:
            conclusion = "PAIR_CORE_CONFIRMATION_INCOMPLETE"
            action = "Re-run only unresolved two-edge confirmations; do not claim PCORE1 yet."
        candidate_summaries.append(
            {
                "candidate_id": candidate_id,
                "edge_set_hash": edge_hash,
                "stage6d8_replay_status": "REPLAY_OK",
                "stage6d8_reconstruction_source": reconstruction["source"],
                "stage6d8_recorded_lower_bound": d8_lower_bound,
                "reconstructed_fingerprint_match": reconstruction[
                    "fingerprint_match"
                ],
                "guided_pool_fingerprint": guided_pool_fingerprint,
                "post_expansion_pool_fingerprint": _pool_fingerprint(
                    curated["curated_options_by_edge"]
                ),
                "all_edge_pair_count": len(guided_pairs),
                "expected_all_edge_pair_count": len(edges) * (len(edges) - 1) // 2,
                "residual_zero_compatible_pair_count": len(confirmed_pairs),
                "confirmed_exact_pair_core_count": sum(
                    bool(row.get("exact_two_edge_core_confirmed"))
                    for row in confirmed_pairs
                ),
                "pair_confirmation_complete": pair_confirmation_complete,
                "geometric_diagonal_pair_count": len(diagonals),
                "non_diagonal_residual_pair_count": len(
                    residual_signatures - diagonal_signatures
                ),
                "pair_bundle_count": sum(
                    1 for row in bundle_rows if row.get("candidate_id") == candidate_id
                ),
                "protected_pair_bundle_count": len(protected_bundle_pairs),
                "protected_witness_replay": protected_replay,
                **replay_fields,
                **{
                    f"post_expansion_{key.removeprefix('guided_')}": value
                    for key, value in post_fields.items()
                },
                "before_expansion": replay_fields,
                "after_expansion": post_fields,
                "pcore_level": pcore_level,
                "joint_30_feasible": joint30,
                "full_detailed_status": detailed_status or "NOT_RUN_MAX_BELOW_30",
                "strict_verify_is_legal": strict_legal,
                "main_bottleneck_conclusion": conclusion,
                "recommended_next_action": action,
            }
        )

    _write_jsonl(paths["guided_witnesses.jsonl"], witness_rows)
    _write_jsonl(paths["edge_pair_compatibility.jsonl"], pair_scan_rows)
    _write_jsonl(paths["residual_pair_cores.jsonl"], residual_rows)
    _write_jsonl(paths["pair_repair_bundles.jsonl"], bundle_rows)
    _write_jsonl(paths["option_retention.jsonl"], retention_rows)
    _write_jsonl(paths["post_expansion_witnesses.jsonl"], post_witness_rows)
    if joint30_rows:
        _write_jsonl(paths["joint_30_assignments.jsonl"], joint30_rows)
    if detailed_rows:
        _write_jsonl(paths["detailed_solutions.jsonl"], detailed_rows)
    if verifier_rows:
        _write_jsonl(paths["strict_verifier_reports.jsonl"], verifier_rows)
    if legal_rows:
        _write_jsonl(paths["strict_legal_layers.jsonl"], legal_rows)

    summary = {
        "stage": "6D.9",
        "run_id": manifest["run_id"],
        "stage6d8_run_id": manifest["stage6d8_binding"]["run_id"],
        "diagnosed_candidate_count": len(candidate_summaries),
        "guided_pool_checkpoint_option_count": all_checkpoint_rows_written,
        "guided_replay_regression_count": replay_regressions,
        "pair_helper_cp_sat_mismatch_count": correctness_mismatches,
        "candidate_summaries": candidate_summaries,
        "all_edge_pair_scan_count": len(pair_scan_rows),
        "base_edge_pair_scan_count": sum(
            row.get("phase") == "BASE" for row in pair_scan_rows
        ),
        "guided_edge_pair_scan_count": sum(
            row.get("phase") == "GUIDED" for row in pair_scan_rows
        ),
        "residual_pair_core_record_count": len(residual_rows),
        "pair_repair_bundle_count": len(bundle_rows),
        "joint_30_assignment_count": len(joint30_rows),
        "full_detailed_tested_count": len(detailed_rows),
        "strict_legal_count": len(legal_rows),
        "run_complete": not bool(fatal_conclusion),
    }
    if fatal_conclusion:
        summary["main_bottleneck_conclusion"] = fatal_conclusion
        summary["recommended_next_action"] = fatal_action
    elif legal_rows:
        summary["main_bottleneck_conclusion"] = "JPAIR7: NEW_STRICT_LEGAL_LAYER_FOUND"
        summary["recommended_next_action"] = "Add the strict-verified layer to the legal pool."
    else:
        conclusions = Counter(
            row.get("main_bottleneck_conclusion", "UNKNOWN")
            for row in candidate_summaries
        )
        summary["main_bottleneck_conclusion"] = conclusions.most_common(1)[0][0] if conclusions else "NO_CANDIDATES"
        summary["recommended_next_action"] = next(
            (
                row["recommended_next_action"]
                for row in candidate_summaries
                if row.get("main_bottleneck_conclusion") == summary["main_bottleneck_conclusion"]
            ),
            "Inspect the saved pair-core artifacts.",
        )
    _write_json(paths["summary.json"], summary)
    manifest["run_completed_at"] = datetime.now(timezone.utc).isoformat()
    manifest["run_complete"] = not bool(fatal_conclusion)
    manifest["artifact_identities"] = {
        name: file_identity(path)
        for name, path in paths.items()
        if path.exists() and name != "run_manifest.json"
    }
    _write_json(paths["run_manifest.json"], manifest)
    print(json.dumps(summary, indent=2))
    return summary


def _reconstruct_stage6d8_pool(
    *,
    candidate: Mapping[str, Any],
    d8_guided: Mapping[str, Any],
    d8_targeted_rows: Sequence[Mapping[str, Any]],
    d8_graph_rows: Sequence[Mapping[str, Any]],
    d8_pair_rows: Sequence[Mapping[str, Any]],
    baseline_options: Mapping[tuple[int, int], Sequence[JointRouteMacroOption]],
    boxes: Mapping[int, Any],
    route_config: Any,
    joint_config: JointAssignmentConfig,
    d8_checkpoint: Path,
    expected_checkpoint_binding: Mapping[str, Any],
    max_guided_options_per_edge: int,
) -> dict[str, Any]:
    candidate_id = candidate.get("candidate_id")
    edge_hash = str(candidate.get("edge_set_hash"))
    edges = [normalize_edge(edge) for edge in candidate.get("edge_list", [])]
    if d8_checkpoint.exists() and d8_checkpoint.stat().st_size:
        try:
            checkpoint_pool = load_guided_pool_checkpoint(
                d8_checkpoint,
                candidate_id=candidate_id,
                expected_checkpoint_binding=expected_checkpoint_binding,
            )
        except ValueError:
            checkpoint_pool = {}
        if checkpoint_pool:
            expected_total = int(d8_guided.get("guided_joint_option_count", 0) or 0)
            actual_total = sum(len(options) for options in checkpoint_pool.values())
            return {
                "guided_options_by_edge": checkpoint_pool,
                "source": "SERIALIZED_STAGE6D8_CHECKPOINT",
                "fingerprint_match": bool(
                    set(checkpoint_pool) == set(edges)
                    and (not expected_total or actual_total == expected_total)
                ),
                "expected_guided_option_count": expected_total,
                "actual_guided_option_count": actual_total,
            }
    graph = next(
        (
            row
            for row in d8_graph_rows
            if str(row.get("candidate_id")) == str(candidate_id)
            and str(row.get("edge_set_hash")) == edge_hash
        ),
        {},
    )
    target_core = [normalize_edge(edge) for edge in d8_guided.get("target_core_edges", [])]
    blocking_vertices = [
        tuple(row["vertex"]) for row in graph.get("top_blocking_vertices", [])
    ]
    blocking_zone_pairs = [
        row["zone_pair"] for row in graph.get("top_blocking_zone_pairs", [])
    ]
    high_conflict_pairs = [
        row["edges"]
        for row in d8_pair_rows
        if str(row.get("candidate_id")) == str(candidate_id)
        and str(row.get("edge_set_hash")) == edge_hash
        and float(row.get("conflict_ratio", 0.0)) >= 0.75
    ]
    expanded_config = JointAssignmentConfig(
        time_limit_seconds=joint_config.time_limit_seconds,
        random_seed=joint_config.random_seed,
        max_skeletons_per_edge=60,
        max_connectors_per_skeleton=12,
        max_joint_options_per_edge=(
            joint_config.max_joint_options_per_edge + max_guided_options_per_edge
        ),
    )
    expanded_options: dict[tuple[int, int], Sequence[JointRouteMacroOption]] = {}
    if target_core:
        expanded_options, _stats = generate_joint_options_for_layer(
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
        max_new_options_per_edge=max_guided_options_per_edge,
    )
    expected = {
        (normalize_edge(row.get("edge", (-1, -1))), str(row.get("option_novelty_hash")))
        for row in d8_targeted_rows
        if str(row.get("candidate_id")) == str(candidate_id)
        and str(row.get("edge_set_hash")) == edge_hash
        and row.get("selected_for_guided_pool") is True
    }
    actual = {
        (normalize_edge(row.get("edge", (-1, -1))), str(row.get("option_novelty_hash")))
        for row in targeted["targeted_option_records"]
        if row.get("selected_for_guided_pool") is True
    }
    expected_total = int(d8_guided.get("guided_joint_option_count", 0) or 0)
    actual_total = sum(
        len(options) for options in targeted["guided_options_by_edge"].values()
    )
    return {
        "guided_options_by_edge": targeted["guided_options_by_edge"],
        "source": "DETERMINISTIC_STAGE6D8_RECONSTRUCTION",
        "fingerprint_match": bool(
            expected == actual
            and (not expected_total or expected_total == actual_total)
        ),
        "expected_guided_option_count": expected_total,
        "actual_guided_option_count": actual_total,
        "expected_selected_novelty_count": len(expected),
        "actual_selected_novelty_count": len(actual),
        "missing_novelty_fingerprints": [
            {"edge": list(edge), "option_novelty_hash": value}
            for edge, value in sorted(expected - actual)
        ],
        "unexpected_novelty_fingerprints": [
            {"edge": list(edge), "option_novelty_hash": value}
            for edge, value in sorted(actual - expected)
        ],
    }


def _make_conditioned_option_provider(
    *,
    boxes: Mapping[int, Any],
    route_config: Any,
    joint_config: JointAssignmentConfig,
    guided_options_by_edge: Mapping[tuple[int, int], Sequence[JointRouteMacroOption]],
    max_guided_options_per_edge: int,
):
    cache: dict[tuple[Any, ...], list[JointRouteMacroOption]] = {}
    expanded_config = JointAssignmentConfig(
        time_limit_seconds=joint_config.time_limit_seconds,
        random_seed=joint_config.random_seed,
        max_skeletons_per_edge=60,
        max_connectors_per_skeleton=12,
        max_joint_options_per_edge=(
            joint_config.max_joint_options_per_edge + max_guided_options_per_edge
        ),
    )

    def provider(
        edge: tuple[int, int],
        avoid_options: Sequence[JointRouteMacroOption],
        context: Mapping[str, Any],
    ) -> Sequence[JointRouteMacroOption]:
        normalized = normalize_edge(edge)
        avoid_vertices = sorted(
            {
                vertex
                for option in avoid_options
                for vertex in option.full_macro_vertices
            }
        )
        key = (
            normalized,
            hashlib.sha256(repr(avoid_vertices).encode("utf-8")).hexdigest(),
            str(context.get("mode", "")),
        )
        if key not in cache:
            generated, _stats = generate_joint_options_for_layer(
                [normalized],
                GRID_COORDS,
                boxes,
                route_config,
                skeleton_hotspots={
                    "hotspot_vertices": [list(point) for point in avoid_vertices],
                    "forbidden_hotspot_vertices": [
                        list(point) for point in avoid_vertices
                    ],
                },
                config=expanded_config,
            )
            cache[key] = [
                *guided_options_by_edge.get(normalized, []),
                *generated.get(normalized, []),
            ]
        return cache[key]

    return provider


def _build_manifest(
    *,
    d8_dir: Path,
    d8_summary_path: Path,
    d8_metadata: Mapping[str, Any],
    template_file: Path,
    macro_file: Path,
    candidates: Sequence[Mapping[str, Any]],
    config: PairCoreClosureConfig,
) -> dict[str, Any]:
    started = datetime.now(timezone.utc)
    source_paths = [
        ROOT / "k16_router/joint_pair_core_closure.py",
        ROOT / "k16_router/joint_conflict_core.py",
        ROOT / "k16_router/joint_skeleton_connector_assignment.py",
        ROOT / "k16_router/body_skeleton_assignment.py",
        ROOT / "k16_router/macro_to_detailed.py",
        ROOT / "k16_router/route_generation.py",
        ROOT / "k16_router/terminal.py",
        ROOT / "k16_router/cpsat_router.py",
        ROOT / "experiments/close_residual_joint_pair_cores.py",
        ROOT / "experiments/diagnose_joint_conflict_core.py",
        ROOT / "experiments/route_actual_derived_macro_feasible_candidates.py",
    ]
    return {
        "stage": "6D.9",
        "code_path_version": CODE_PATH_VERSION,
        "run_id": f"{started.strftime('%Y%m%dT%H%M%S%fZ')}-pair-core",
        "run_started_at": started.isoformat(),
        "stage6d8_binding": {
            "directory": str(d8_dir),
            "run_id": str(d8_metadata.get("run_id", "")),
            "summary_sha256": sha256_file(d8_summary_path),
            "code_path_version": d8_metadata.get("code_path_version"),
            "git_commit_hash": d8_metadata.get("git_commit_hash"),
            "git_worktree_dirty": d8_metadata.get("git_worktree_dirty"),
            "generation_parameters": {
                key: d8_metadata.get(key)
                for key in (
                    "max_witnesses",
                    "max_core_options_per_edge",
                    "time_limit_seconds",
                    "max_routes_per_edge",
                )
            },
        },
        "candidate_edge_set_hashes": [
            str(candidate.get("edge_set_hash")) for candidate in candidates
        ],
        "template_identity": file_identity(template_file),
        "macro_candidate_identity": file_identity(macro_file),
        "source_fingerprint": source_fingerprint(source_paths),
        "current_git_state": _git_state(),
        "closure_parameters": {
            key: getattr(config, key) for key in config.__dataclass_fields__
        },
    }


def _run_smoke(output_dir: str | Path) -> dict[str, Any]:
    from types import SimpleNamespace

    output = _prepare_output(output_dir)
    edge_a, edge_b = (0, 1), (2, 3)

    def option(edge: tuple[int, int], option_id: str, vertex: tuple[int, int]):
        return JointRouteMacroOption(
            edge=edge,
            joint_option_id=option_id,
            skeleton_id=f"s_{option_id}",
            skeleton_template_id="smoke",
            connector_option_id=f"c_{option_id}",
            skeleton_core_vertices=frozenset({vertex}),
            skeleton_core_edges=frozenset(),
            terminal_stub_vertices=frozenset(),
            terminal_adjacent_vertices=frozenset(),
            entry_connector_vertices=frozenset(),
            exit_connector_vertices=frozenset(),
            fixed_node_detour_vertices=frozenset(),
            funnel_vertices=frozenset(),
            full_macro_vertices=frozenset({vertex}),
            full_macro_edges=frozenset(),
            envelope_policy="EXACT_CORE",
            estimated_length=1,
            estimated_bends=0,
            estimated_pressure_score=0,
            connector_length=0,
            connector_bend_count=0,
            route_option=SimpleNamespace(resource_polyline=((0, 0), (1, 0))),
        )

    options = {
        edge_a: [option(edge_a, "a", (1, 1))],
        edge_b: [option(edge_b, "b", (2, 2))],
    }
    pair = exact_edge_pair_compatibility(edge_a, edge_b, options)
    summary = {
        "stage": "6D.9",
        "smoke": True,
        "tested_candidate_count": 1,
        "pair_scan_count": 1,
        "compatible_option_pairs": pair["compatible_option_pairs"],
        "run_complete": True,
    }
    for name in REQUIRED_OUTPUTS:
        path = output / name
        if name.endswith(".jsonl"):
            _write_jsonl(path, [pair] if name == "edge_pair_compatibility.jsonl" else [])
        else:
            _write_json(path, summary)
    print(json.dumps(summary, indent=2))
    return summary


def _prepare_output(output_dir: str | Path) -> Path:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    for name in (*REQUIRED_OUTPUTS, *GATED_OUTPUTS):
        path = output / name
        if path.exists():
            path.unlink()
    for name in REQUIRED_OUTPUTS:
        if name.endswith(".jsonl"):
            (output / name).write_text("", encoding="utf-8")
    return output


def _stop_before_candidates(
    output: Path,
    paths: Mapping[str, Path],
    conclusion: str,
    action: str,
) -> dict[str, Any]:
    manifest = {
        "stage": "6D.9",
        "run_id": "INPUT_GATE_FAILED",
        "run_complete": False,
    }
    _write_json(paths["run_manifest.json"], manifest)
    return _finalize_stopped_summary(paths, manifest, conclusion, action)


def _finalize_stopped_summary(
    paths: Mapping[str, Path],
    manifest: Mapping[str, Any],
    conclusion: str,
    action: str,
) -> dict[str, Any]:
    summary = {
        "stage": "6D.9",
        "run_id": manifest.get("run_id"),
        "diagnosed_candidate_count": 0,
        "main_bottleneck_conclusion": conclusion,
        "recommended_next_action": action,
        "run_complete": False,
    }
    _write_json(paths["summary.json"], summary)
    print(json.dumps(summary, indent=2))
    return summary


def _candidate_row(candidate_id: Any, edge_hash: str, **values: Any) -> dict[str, Any]:
    return {"candidate_id": candidate_id, "edge_set_hash": edge_hash, **values}


def _resolve_input_path(value: Any, root: Path) -> Path:
    if value in (None, ""):
        return root / "__missing_stage6d8_input__"
    path = Path(str(value or ""))
    if path.exists():
        return path
    candidate = root / path
    return candidate


def _read_json(path: str | Path) -> dict[str, Any]:
    item = Path(path)
    return json.loads(item.read_text(encoding="utf-8")) if item.exists() else {}


def _read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    item = Path(path)
    if not item.exists():
        return []
    return [json.loads(line) for line in item.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_json(path: str | Path, value: Mapping[str, Any]) -> None:
    Path(path).write_text(json.dumps(_json_safe(value), indent=2), encoding="utf-8")


def _write_jsonl(path: str | Path, rows: Sequence[Mapping[str, Any]]) -> None:
    with Path(path).open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(_json_safe(row), sort_keys=True) + "\n")


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items() if not str(key).startswith("_")}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "to_json"):
        return _json_safe(value.to_json())
    return value


def _json_sha256(value: Any) -> str:
    encoded = json.dumps(_json_safe(value), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _git_state() -> dict[str, Any]:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=normal"],
            cwd=ROOT,
            text=True,
        )
        return {"commit": commit, "worktree_dirty": bool(status.strip())}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": "UNKNOWN", "worktree_dirty": None}


def _pool_fingerprint(
    options_by_edge: Mapping[tuple[int, int], Sequence[JointRouteMacroOption]],
) -> str:
    payload = {
        f"({edge[0]},{edge[1]})": sorted(
            canonical_option_fingerprint(option) for option in options
        )
        for edge, options in sorted(options_by_edge.items())
    }
    return _json_sha256(payload)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage 6D.9 exact residual pair-core closure."
    )
    parser.add_argument("--stage6d8-dir", type=Path, default=DEFAULT_STAGE6D8)
    parser.add_argument("--candidate-count", type=int, default=2)
    parser.add_argument("--max-edge-set-witnesses", type=int, default=20)
    parser.add_argument("--max-option-witnesses-per-edge-set", type=int, default=2)
    parser.add_argument("--max-anchor-witnesses-per-pair", type=int, default=6)
    parser.add_argument("--max-pair-bundles-per-pair", type=int, default=80)
    parser.add_argument("--max-guided-options-per-edge", type=int, default=40)
    parser.add_argument("--time-limit-seconds", type=float, default=30.0)
    parser.add_argument("--random-seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--smoke", action="store_true", help="Run a tiny synthetic smoke only.")
    return parser.parse_args(argv)


def main(args: argparse.Namespace | None = None) -> dict[str, Any]:
    parsed = args or parse_args()
    return run_pair_core_closure(
        stage6d8_dir=parsed.stage6d8_dir,
        candidate_count=parsed.candidate_count,
        max_edge_set_witnesses=parsed.max_edge_set_witnesses,
        max_option_witnesses_per_edge_set=parsed.max_option_witnesses_per_edge_set,
        max_anchor_witnesses_per_pair=parsed.max_anchor_witnesses_per_pair,
        max_pair_bundles_per_pair=parsed.max_pair_bundles_per_pair,
        max_guided_options_per_edge=parsed.max_guided_options_per_edge,
        time_limit_seconds=parsed.time_limit_seconds,
        random_seed=parsed.random_seed,
        output_dir=parsed.output_dir,
        smoke=parsed.smoke,
    )


if __name__ == "__main__":
    main()
