from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Mapping

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k16_router.cpsat_router import solve_route_options  # noqa: E402
from k16_router.layer_benchmarks import ROW_K4_STRESS  # noqa: E402
from k16_router.planarity import check_layer_planarity  # noqa: E402
from k16_router.problem import GRID_COORDS  # noqa: E402
from k16_router.route_generation import CandidateRouteConfig, generate_route_options_for_layer  # noqa: E402
from k16_router.row_k4_diagnostics import build_row_k4_diagnostics, generate_hotspot_avoiding_candidates  # noqa: E402
from k16_router.terminal import build_terminal_boxes  # noqa: E402

_PLOT_IMPORT_ERROR = "Plotting ROW_K4 diagnostics requires matplotlib. Install matplotlib or run without --make-plots."


def run_row_k4_diagnostics(
    output_root: str | Path | None = None,
    config: CandidateRouteConfig | None = None,
    include_grid_flow_oracle: bool = True,
    include_hotspot_candidates: bool = True,
    max_conflict_pair_checks: int | None = None,
    max_subset_time_limit_seconds: float | None = None,
    make_plots: bool = True,
    diagnostics_filename: str = "row_k4_diagnostics.json",
    log_filename: str | None = None,
    mode_name: str = "diagnostic",
) -> dict[str, object]:
    """Run the focused Stage 5.8 diagnostics for ROW_K4_STRESS only."""
    start_time = time.perf_counter()
    output_dir = Path(output_root) if output_root is not None else ROOT / "outputs"
    benchmark_dir = output_dir / "benchmarks" / ROW_K4_STRESS.name
    benchmark_dir.mkdir(parents=True, exist_ok=True)
    violations_path = benchmark_dir / "strict_violations_from_relaxed_solution.json"
    strict_violation_count_before = _read_existing_strict_violation_count(violations_path)
    cfg = config or CandidateRouteConfig(
        config_name="ROW_K4_DIAGNOSTIC",
        max_routes_per_edge=50,
        grid_margin=15,
        outer_margin_levels=3,
        port_slack=0,
        force_port_pair_enumeration=True,
        time_limit_seconds=3,
        num_workers=8,
        run_optimization_after_feasible=False,
    )
    layer_edges = ROW_K4_STRESS.layer_edges()
    planarity_status = check_layer_planarity(layer_edges, nodes=range(len(GRID_COORDS)))
    terminal_boxes = build_terminal_boxes(GRID_COORDS, layer_edges, cfg)
    route_options = generate_route_options_for_layer(layer_edges, GRID_COORDS, terminal_boxes, cfg)
    diagnostics = build_row_k4_diagnostics(
        layer_edges,
        GRID_COORDS,
        terminal_boxes,
        route_options,
        cfg,
        planarity_status,
        include_grid_flow_oracle=include_grid_flow_oracle,
        include_hotspot_candidates=include_hotspot_candidates,
        max_conflict_pair_checks=max_conflict_pair_checks,
        max_subset_time_limit_seconds=max_subset_time_limit_seconds,
        strict_violation_count_before=strict_violation_count_before,
    )
    diagnostics_path = benchmark_dir / diagnostics_filename
    diagnostics_path.write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")
    (benchmark_dir / "selected_relaxed_solution.json").write_text(
        json.dumps(diagnostics.get("selected_relaxed_solution", {}), indent=2),
        encoding="utf-8",
    )
    violations_path.write_text(
        json.dumps(diagnostics.get("strict_violations_from_relaxed_solution", {}), indent=2),
        encoding="utf-8",
    )

    if make_plots:
        _plot_candidate_routes_debug(route_options, terminal_boxes, GRID_COORDS, output_path=benchmark_dir / "row_k4_candidate_routes_debug.png")
        if include_hotspot_candidates:
            hotspot_options = generate_hotspot_avoiding_candidates(layer_edges, GRID_COORDS, terminal_boxes, cfg, route_options)
            _plot_candidate_routes_debug(hotspot_options, terminal_boxes, GRID_COORDS, output_path=benchmark_dir / "row_k4_hotspot_candidates_debug.png")
            hotspot_result = solve_route_options(layer_edges, hotspot_options, cfg, terminal_boxes=terminal_boxes, coords=GRID_COORDS, include_failure_diagnostics=False)
            if hotspot_result["status"] in {"OPTIMAL", "FEASIBLE"} and hotspot_result.get("verify_report", {}).get("is_legal"):
                _require_matplotlib_for_plots()
                from experiments.run_cpsat_benchmarks import _json_safe_solution, _plot_selected_solution

                (benchmark_dir / "solution.json").write_text(json.dumps(_json_safe_solution(hotspot_result), indent=2), encoding="utf-8")
                _plot_selected_solution(hotspot_result, terminal_boxes, benchmark_dir / "solution.png")

    if log_filename:
        elapsed_seconds = time.perf_counter() - start_time
        _write_mode_log(
            benchmark_dir / log_filename,
            mode_name=mode_name,
            config=cfg,
            diagnostics_filename=diagnostics_filename,
            include_grid_flow_oracle=include_grid_flow_oracle,
            include_hotspot_candidates=include_hotspot_candidates,
            max_conflict_pair_checks=max_conflict_pair_checks,
            max_subset_time_limit_seconds=max_subset_time_limit_seconds,
            make_plots=make_plots,
            elapsed_seconds=elapsed_seconds,
            report=diagnostics,
        )

    return diagnostics


def main() -> None:
    args = _parse_args()
    mode = "medium" if args.medium else "quick" if args.quick else "default"
    settings = _mode_settings(
        mode,
        make_plots=args.make_plots,
        skip_grid_flow_oracle=args.skip_grid_flow_oracle,
        enable_hotspot_regeneration=args.enable_hotspot_regeneration,
        max_conflict_pair_checks=args.max_conflict_pair_checks,
        max_subset_time_limit_seconds=args.max_subset_time_limit_seconds,
    )
    try:
        report = run_row_k4_diagnostics(**settings)
    except RuntimeError as error:
        if str(error) == _PLOT_IMPORT_ERROR:
            raise SystemExit(str(error)) from error
        raise
    print(json.dumps(_summary(report), indent=2))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run focused ROW_K4_STRESS diagnostics.")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--quick", action="store_true", help="Run bounded smoke diagnostics for ROW_K4_STRESS.")
    mode_group.add_argument("--medium", action="store_true", help="Run medium-budget ROW_K4_STRESS validation diagnostics.")
    parser.add_argument("--make-plots", action="store_true", help="Write debug PNGs in addition to JSON.")
    parser.add_argument("--skip-grid-flow-oracle", action="store_true", help="Skip the optional grid-flow oracle.")
    parser.add_argument("--enable-hotspot-regeneration", action="store_true", help="Run the slower hotspot-avoiding second pass.")
    parser.add_argument("--max-conflict-pair-checks", type=int, default=None)
    parser.add_argument("--max-subset-time-limit-seconds", type=float, default=None)
    return parser.parse_args()


def _mode_settings(
    mode: str,
    *,
    make_plots: bool,
    skip_grid_flow_oracle: bool = False,
    enable_hotspot_regeneration: bool = False,
    max_conflict_pair_checks: int | None = None,
    max_subset_time_limit_seconds: float | None = None,
) -> dict[str, object]:
    if mode == "quick":
        return {
            "config": _bounded_row_k4_config("ROW_K4_QUICK_DIAGNOSTIC", max_routes_per_edge=20),
            "include_grid_flow_oracle": False,
            "include_hotspot_candidates": bool(enable_hotspot_regeneration),
            "max_conflict_pair_checks": 200000,
            "max_subset_time_limit_seconds": 10,
            "make_plots": make_plots,
            "diagnostics_filename": "row_k4_diagnostics.json",
            "log_filename": None,
            "mode_name": "quick",
        }
    if mode == "medium":
        return {
            "config": _bounded_row_k4_config("ROW_K4_MEDIUM_DIAGNOSTIC", max_routes_per_edge=50),
            "include_grid_flow_oracle": False,
            "include_hotspot_candidates": False,
            "max_conflict_pair_checks": 500000,
            "max_subset_time_limit_seconds": 60,
            "make_plots": make_plots,
            "diagnostics_filename": "row_k4_diagnostics_medium.json",
            "log_filename": "row_k4_medium.log",
            "mode_name": "medium",
        }
    if mode == "default":
        return {
            "config": None,
            "include_grid_flow_oracle": not skip_grid_flow_oracle,
            "include_hotspot_candidates": bool(enable_hotspot_regeneration),
            "max_conflict_pair_checks": max_conflict_pair_checks,
            "max_subset_time_limit_seconds": max_subset_time_limit_seconds,
            "make_plots": make_plots,
            "diagnostics_filename": "row_k4_diagnostics.json",
            "log_filename": None,
            "mode_name": "default",
        }
    raise ValueError(f"Unknown ROW_K4 diagnostics mode: {mode}")


def _bounded_row_k4_config(config_name: str, *, max_routes_per_edge: int) -> CandidateRouteConfig:
    return CandidateRouteConfig(
        config_name=config_name,
        max_routes_per_edge=max_routes_per_edge,
        grid_margin=15,
        outer_margin_levels=3,
        port_slack=0,
        force_port_pair_enumeration=True,
        time_limit_seconds=3,
        num_workers=8,
        run_optimization_after_feasible=False,
    )


def _summary(report: Mapping[str, object]) -> dict[str, object]:
    return {
        "benchmark_name": report.get("benchmark_name"),
        "planar": (report.get("planarity_status") or {}).get("is_planar") if isinstance(report.get("planarity_status"), Mapping) else None,
        "failure_type": (report.get("failure_report") or {}).get("failure_type") if isinstance(report.get("failure_report"), Mapping) else None,
        "max_routable_subset_count": report.get("max_routable_subset_count"),
        "grid_flow_oracle_status": (report.get("grid_flow_oracle_result") or {}).get("status") if isinstance(report.get("grid_flow_oracle_result"), Mapping) else None,
        "hotspot_status": (report.get("hotspot_avoiding_candidate_result") or {}).get("status") if isinstance(report.get("hotspot_avoiding_candidate_result"), Mapping) else None,
    }


def _read_existing_strict_violation_count(path: Path) -> int | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text())
    except json.JSONDecodeError:
        return None
    value = data.get("strict_shared_vertex_count")
    return int(value) if value is not None else None


def _require_matplotlib_for_plots() -> None:
    try:
        import matplotlib
    except ImportError as error:
        raise RuntimeError(_PLOT_IMPORT_ERROR) from error

    matplotlib.use("Agg")


def _plot_candidate_routes_debug(*args: object, **kwargs: object) -> object:
    _require_matplotlib_for_plots()
    try:
        from k16_router.visualize import plot_candidate_routes_debug

        return plot_candidate_routes_debug(*args, **kwargs)
    except ImportError as error:
        raise RuntimeError(_PLOT_IMPORT_ERROR) from error


def _write_mode_log(
    path: Path,
    *,
    mode_name: str,
    config: CandidateRouteConfig,
    diagnostics_filename: str,
    include_grid_flow_oracle: bool,
    include_hotspot_candidates: bool,
    max_conflict_pair_checks: int | None,
    max_subset_time_limit_seconds: float | None,
    make_plots: bool,
    elapsed_seconds: float,
    report: Mapping[str, object],
) -> None:
    lines = [
        f"mode={mode_name}",
        f"config_name={config.config_name}",
        f"max_routes_per_edge={config.max_routes_per_edge}",
        f"skip_grid_flow_oracle={not include_grid_flow_oracle}",
        f"hotspot_regeneration={include_hotspot_candidates}",
        f"max_conflict_pair_checks={max_conflict_pair_checks}",
        f"max_subset_time_limit_seconds={max_subset_time_limit_seconds}",
        f"make_plots={make_plots}",
        f"diagnostics_file={diagnostics_filename}",
        f"elapsed_seconds={elapsed_seconds:.3f}",
        f"summary={json.dumps(_summary(report), sort_keys=True)}",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
