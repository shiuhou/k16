from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k16_router.autonomous_strict_layer_discovery import (  # noqa: E402
    AUTHORIZED_BRANCH,
    DiscoveryConfig,
    run_autonomous_discovery,
    write_source_freeze_manifest,
)

DEFAULT_STAGE6D10 = (
    ROOT / "outputs/legal_layer_pool/stage6d10_promotion"
)
DEFAULT_POOL = (
    ROOT / "outputs/legal_layer_pool/canonical_strict_pool"
)
DEFAULT_MACRO = (
    ROOT
    / "outputs/legal_layer_pool/"
    "body_skeleton_scan_actual_derived_full/"
    "macro_feasible_candidates.jsonl"
)
DEFAULT_TEMPLATES = (
    ROOT
    / "outputs/legal_layer_pool/body_skeleton_templates/"
    "actual_derived_templates_v3.jsonl"
)
DEFAULT_CALIBRATION = (
    ROOT
    / "outputs/legal_layer_pool/"
    "joint_skeleton_connector_calibration/summary.json"
)
DEFAULT_OUTPUT = (
    ROOT
    / "outputs/legal_layer_pool/"
    "stage6d11_autonomous_discovery_v1"
)


def parse_args(
    argv: Sequence[str] | None = None,
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Stage 6D.11 exact-cover-frontier strict-layer "
            "discovery controller."
        )
    )
    parser.add_argument(
        "--stage6d10-dir",
        default=str(DEFAULT_STAGE6D10),
    )
    parser.add_argument(
        "--canonical-pool-dir",
        default=str(DEFAULT_POOL),
    )
    parser.add_argument(
        "--macro-candidate-file",
        default=str(DEFAULT_MACRO),
    )
    parser.add_argument(
        "--template-file",
        default=str(DEFAULT_TEMPLATES),
    )
    parser.add_argument(
        "--calibration-summary-file",
        default=str(DEFAULT_CALIBRATION),
    )
    parser.add_argument(
        "--expected-stage6d9-run-id",
        default="20260716T194331926741Z-pair-core",
    )
    parser.add_argument(
        "--stage6d9-start-anchor",
        default="54cee83",
    )
    parser.add_argument(
        "--expected-branch",
        default=AUTHORIZED_BRANCH,
    )
    parser.add_argument(
        "--authorized-branch-override",
        action="store_true",
        help=(
            "Record the user's explicit replacement of the stale "
            "Stage 6D.8 branch requirement."
        ),
    )
    parser.add_argument(
        "--stale-expected-branch",
        default="agent/stage6d8-conflict-core",
    )
    parser.add_argument(
        "--max-search-wall-clock-seconds",
        type=float,
        default=28_800.0,
    )
    parser.add_argument(
        "--finalization-reserve-seconds",
        type=float,
        default=1_800.0,
    )
    parser.add_argument(
        "--max-screened-candidates",
        type=int,
        default=96,
    )
    parser.add_argument(
        "--max-full-pipeline-attempts",
        type=int,
        default=24,
    )
    parser.add_argument(
        "--max-orientations-per-orbit",
        type=int,
        default=2,
    )
    parser.add_argument(
        "--max-near-complete-orientations-per-orbit",
        type=int,
        default=4,
    )
    parser.add_argument(
        "--max-abstract-plans",
        type=int,
        default=1000,
    )
    parser.add_argument(
        "--quick-solve-seconds",
        type=float,
        default=10.0,
    )
    parser.add_argument(
        "--standard-solve-seconds",
        type=float,
        default=30.0,
    )
    parser.add_argument(
        "--max-edge-set-witnesses",
        type=int,
        default=20,
    )
    parser.add_argument(
        "--max-option-witnesses-per-edge-set",
        type=int,
        default=2,
    )
    parser.add_argument(
        "--max-anchor-witnesses-per-pair",
        type=int,
        default=6,
    )
    parser.add_argument(
        "--max-core-options-per-edge",
        type=int,
        default=40,
    )
    parser.add_argument(
        "--max-pair-bundles-per-pair",
        type=int,
        default=80,
    )
    parser.add_argument(
        "--max-guided-options-per-edge",
        type=int,
        default=40,
    )
    parser.add_argument(
        "--max-routes-per-edge",
        type=int,
        default=200,
    )
    parser.add_argument(
        "--per-verifier-timeout-seconds",
        type=float,
        default=30.0,
    )
    parser.add_argument(
        "--num-solver-workers",
        type=int,
        default=8,
    )
    parser.add_argument("--random-seed", type=int, default=0)
    parser.add_argument(
        "--promote-strict-legal",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--run-exact-cover-when-ready",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--source-freeze-file",
        help=(
            "Precomputed source/config/input freeze manifest that "
            "must exactly match before the controller starts."
        ),
    )
    parser.add_argument(
        "--prepare-source-freeze-only",
        action="store_true",
        help=(
            "Atomically write --source-freeze-file and exit without "
            "creating or running a controller epoch."
        ),
    )
    parser.add_argument(
        "--heartbeat-interval-seconds",
        type=float,
        default=300.0,
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--resume-additional-search-wall-clock-seconds",
        type=float,
        default=0.0,
    )
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--code-epoch", type=int, default=0)
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT),
    )
    return parser.parse_args(argv)


def build_config(args: argparse.Namespace) -> DiscoveryConfig:
    smoke = bool(args.smoke)
    return DiscoveryConfig(
        stage6d10_dir=args.stage6d10_dir,
        canonical_pool_dir=args.canonical_pool_dir,
        macro_candidate_file=args.macro_candidate_file,
        template_file=args.template_file,
        calibration_summary_file=(
            args.calibration_summary_file
        ),
        output_dir=args.output_dir,
        expected_stage6d9_run_id=(
            args.expected_stage6d9_run_id
        ),
        stage6d9_start_anchor=args.stage6d9_start_anchor,
        expected_branch=args.expected_branch,
        authorized_branch_override=bool(
            args.authorized_branch_override
        ),
        stale_expected_branch=args.stale_expected_branch,
        max_search_wall_clock_seconds=(
            min(args.max_search_wall_clock_seconds, 180.0)
            if smoke
            else args.max_search_wall_clock_seconds
        ),
        finalization_reserve_seconds=(
            0.0
            if smoke
            else args.finalization_reserve_seconds
        ),
        max_screened_candidates=(
            min(args.max_screened_candidates, 1)
            if smoke
            else args.max_screened_candidates
        ),
        max_full_pipeline_attempts=(
            0
            if smoke
            else args.max_full_pipeline_attempts
        ),
        max_orientations_per_orbit=(
            args.max_orientations_per_orbit
        ),
        max_near_complete_orientations_per_orbit=(
            args.max_near_complete_orientations_per_orbit
        ),
        max_abstract_plans=args.max_abstract_plans,
        quick_solve_seconds=(
            min(args.quick_solve_seconds, 1.0)
            if smoke
            else args.quick_solve_seconds
        ),
        standard_solve_seconds=args.standard_solve_seconds,
        max_edge_set_witnesses=(
            args.max_edge_set_witnesses
        ),
        max_option_witnesses_per_edge_set=(
            args.max_option_witnesses_per_edge_set
        ),
        max_anchor_witnesses_per_pair=(
            args.max_anchor_witnesses_per_pair
        ),
        max_core_options_per_edge=(
            args.max_core_options_per_edge
        ),
        max_pair_bundles_per_pair=(
            args.max_pair_bundles_per_pair
        ),
        max_guided_options_per_edge=(
            args.max_guided_options_per_edge
        ),
        max_routes_per_edge=args.max_routes_per_edge,
        per_verifier_timeout_seconds=(
            args.per_verifier_timeout_seconds
        ),
        random_seed=args.random_seed,
        num_solver_workers=args.num_solver_workers,
        promote_strict_legal=bool(
            args.promote_strict_legal and not smoke
        ),
        run_exact_cover_when_ready=bool(
            args.run_exact_cover_when_ready
        ),
        source_freeze_file=args.source_freeze_file,
        heartbeat_interval_seconds=(
            args.heartbeat_interval_seconds
        ),
        resume=args.resume,
        resume_additional_search_wall_clock_seconds=(
            args.resume_additional_search_wall_clock_seconds
        ),
        smoke=smoke,
        code_epoch=args.code_epoch,
    )


def main(
    args: argparse.Namespace | None = None,
) -> dict[str, object]:
    args = args or parse_args()
    config = build_config(args)
    if args.prepare_source_freeze_only:
        if not args.source_freeze_file:
            raise SystemExit(
                "--prepare-source-freeze-only requires "
                "--source-freeze-file"
            )
        summary = write_source_freeze_manifest(
            config,
            root=ROOT,
            output_path=args.source_freeze_file,
        )
        print(json.dumps(summary, indent=2))
        return summary
    summary = run_autonomous_discovery(
        config,
        root=ROOT,
    )
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
