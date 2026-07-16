from __future__ import annotations

import builtins
import json

import pytest

from experiments.run_candidate_routes_benchmarks import run_candidate_benchmarks
from experiments.run_row_k4_diagnostics import _mode_settings, _plot_candidate_routes_debug, run_row_k4_diagnostics
from k16_router.layer_benchmarks import ROW_K4_STRESS
from k16_router.problem import GRID_COORDS
from k16_router.row_k4_diagnostics import (
    classify_planar_unroutable_failure,
    classify_vertex_conflicts,
    solve_max_routable_subset,
)
from k16_router.route_generation import CandidateRouteConfig, RouteOption, generate_route_options_for_layer
from k16_router.terminal import Port, build_terminal_boxes


def _port(port_id: str, node: int) -> Port:
    return Port(
        port_id=port_id,
        node=node,
        side="E",
        coord=(node * 10 + 1, 0),
        stub_start=(node * 10 + 1, 0),
        stub_end=(node * 10 + 2, 0),
    )


def _option(
    edge: tuple[int, int],
    route_index: int,
    grid_edges: set[tuple[tuple[int, int], tuple[int, int]]],
    grid_vertices: set[tuple[int, int]],
) -> RouteOption:
    start_port = _port(f"n{edge[0]}_E{route_index}", edge[0])
    end_port = _port(f"n{edge[1]}_W{route_index}", edge[1])
    return RouteOption(
        edge=edge,
        start_port=start_port,
        end_port=end_port,
        polyline=((edge[0] * 10 + 2, route_index), (edge[1] * 10 + 2, route_index)),
        grid_edges=grid_edges,
        grid_vertices=grid_vertices,
        used_ports=(start_port.port_id, end_port.port_id),
        length=10,
        bend_count=0,
        outside_penalty=0,
        score=route_index + 1,
        legality_report={"valid": True},
        resource_polyline=((edge[0] * 10 + 1, route_index), (edge[1] * 10 + 1, route_index)),
    )


def test_candidate_runner_skips_generation_for_nonplanar_layer(tmp_path, monkeypatch):
    class NonPlanarBenchmark:
        name = "K33_NONPLANAR"

        def layer_edges(self):
            return [(u, v) for u in [0, 1, 2] for v in [3, 4, 5]]

    def fail_if_called(*args, **kwargs):
        raise AssertionError("non-planar benchmark should not generate route candidates")

    monkeypatch.setattr(
        "experiments.run_candidate_routes_benchmarks.generate_route_options_for_layer",
        fail_if_called,
    )

    summary = run_candidate_benchmarks([NonPlanarBenchmark()], tmp_path)

    assert summary[0]["skipped_candidate_generation"] is True
    assert summary[0]["abstract_planarity_status"]["is_planar"] is False


def test_classify_vertex_conflicts_detects_true_crossing():
    conflicts = classify_vertex_conflicts(
        ((0, 1), ((0, 0), (10, 0))),
        ((2, 3), ((5, -5), (5, 5))),
    )

    assert conflicts == [{"vertex": [5, 0], "conflict_type": "TRUE_CROSSING"}]


def test_classify_vertex_conflicts_detects_touch_at_bend():
    conflicts = classify_vertex_conflicts(
        ((0, 1), ((0, 0), (5, 0), (5, 5))),
        ((2, 3), ((5, -5), (5, 0), (10, 0))),
    )

    assert {"vertex": [5, 0], "conflict_type": "TOUCH_AT_BEND"} in conflicts


def test_solve_max_routable_subset_selects_all_when_feasible():
    route_options = {
        (0, 1): [_option((0, 1), 0, {((0, 0), (1, 0))}, {(0, 0), (1, 0)})],
        (2, 3): [_option((2, 3), 0, {((2, 0), (3, 0))}, {(2, 0), (3, 0)})],
    }

    result = solve_max_routable_subset(list(route_options), route_options, CandidateRouteConfig())

    assert result["max_selected_edges"] == 2
    assert result["unrouted_edges"] == []


def test_solve_max_routable_subset_leaves_conflicting_edge_unrouted():
    shared = {((0, 0), (1, 0))}
    route_options = {
        (0, 1): [_option((0, 1), 0, shared, {(0, 0), (1, 0)})],
        (2, 3): [_option((2, 3), 0, shared, {(2, 0), (3, 0)})],
    }

    result = solve_max_routable_subset(list(route_options), route_options, CandidateRouteConfig())

    assert result["max_selected_edges"] == 1
    assert len(result["unrouted_edges"]) == 1
    assert result["blocking_resources"]


def test_planar_unroutable_classification_prefers_vertex_rule_relaxation():
    classification = classify_planar_unroutable_failure(
        candidate_status="INFEASIBLE",
        vertex_relaxation_status={
            "strict_vertex_capacity": "INFEASIBLE",
            "crossing_only_vertex_rule": "OPTIMAL",
            "no_vertex_capacity": "OPTIMAL",
            "terminal_relaxed_vertex_rule": "INFEASIBLE",
        },
        grid_flow_oracle_status="INFEASIBLE",
        max_selected_edges=29,
        edge_count=30,
    )

    assert classification["failure_type"] == "TYPE R4: vertex_rule_too_strict_for_current_candidate_set"


def test_row_k4_diagnostic_runner_writes_focused_report(tmp_path):
    config = CandidateRouteConfig(max_routes_per_edge=4, time_limit_seconds=1, num_workers=2, run_optimization_after_feasible=False)

    report = run_row_k4_diagnostics(tmp_path, config=config, include_grid_flow_oracle=False, make_plots=False)
    saved = json.loads((tmp_path / "benchmarks" / "ROW_K4_STRESS" / "row_k4_diagnostics.json").read_text())

    assert report["benchmark_name"] == "ROW_K4_STRESS"
    assert saved["planarity_status"]["is_planar"] is True
    assert "max_routable_subset" in saved
    assert "vertex_relaxation_status" in saved
    assert "top_vertex_conflicts" in saved
    assert "top_edge_pair_conflict_ratio" in saved


def test_same_row_edge_final_candidates_include_row_channel_family():
    config = CandidateRouteConfig(max_routes_per_edge=20, grid_margin=15, outer_margin_levels=3, force_port_pair_enumeration=True)
    layer_edges = ROW_K4_STRESS.layer_edges()
    terminal_boxes = build_terminal_boxes(GRID_COORDS, layer_edges, config)

    route_options = generate_route_options_for_layer([(0, 3)], GRID_COORDS, terminal_boxes, config)
    families = {option.route_family for option in route_options[(0, 3)]}

    assert any(family.startswith("ROW_CHANNEL_") for family in families)


def test_same_column_edge_final_candidates_include_col_channel_family():
    config = CandidateRouteConfig(max_routes_per_edge=20, grid_margin=15, outer_margin_levels=3, force_port_pair_enumeration=True)
    layer_edges = ROW_K4_STRESS.layer_edges()
    terminal_boxes = build_terminal_boxes(GRID_COORDS, layer_edges, config)

    route_options = generate_route_options_for_layer([(0, 4)], GRID_COORDS, terminal_boxes, config)
    families = {option.route_family for option in route_options[(0, 4)]}

    assert any(family.startswith("COL_CHANNEL_") for family in families)


def test_row_k4_quick_report_includes_channel_family_counts(tmp_path):
    config = CandidateRouteConfig(max_routes_per_edge=20, grid_margin=15, outer_margin_levels=3, force_port_pair_enumeration=True, time_limit_seconds=1)

    report = run_row_k4_diagnostics(
        tmp_path,
        config=config,
        include_grid_flow_oracle=False,
        include_hotspot_candidates=False,
        max_conflict_pair_checks=200000,
        max_subset_time_limit_seconds=10,
        make_plots=False,
    )

    family_counts = report["route_family_counts"]
    assert any(family.startswith("ROW_CHANNEL_") for family in family_counts)
    assert any(family.startswith("COL_CHANNEL_") for family in family_counts)
    assert any(
        family in family_counts
        for family in {
            "BEND_AVOIDANCE_JOG",
            "TOUCH_AVOIDANCE_JOG",
            "STUB_SEPARATION_JOG",
            "ROW_CHANNEL_LANE_SHIFT",
            "COL_CHANNEL_LANE_SHIFT",
        }
    )
    assert any(
        family in family_counts
        for family in {
            "STUB_SEPARATION_JOG_N",
            "STUB_SEPARATION_JOG_E",
            "STUB_SEPARATION_JOG_S",
            "STUB_SEPARATION_JOG_W",
            "TERMINAL_ESCAPE_LANE_1",
            "TERMINAL_ESCAPE_LANE_2",
            "TERMINAL_ESCAPE_LANE_3",
            "PORT_STUB_DOGLEG_LEFT",
            "PORT_STUB_DOGLEG_RIGHT",
        }
    )
    assert "shared_stub_vertex_count" in report
    assert "shared_stub_vertices" in report
    assert "stub_separation_family_counts" in report
    assert "strict_violation_count_before" in report
    assert "strict_violation_count_after_if_relaxed_solution_reselected" in report

    relaxed_path = tmp_path / "benchmarks" / "ROW_K4_STRESS" / "selected_relaxed_solution.json"
    violations_path = tmp_path / "benchmarks" / "ROW_K4_STRESS" / "strict_violations_from_relaxed_solution.json"
    assert relaxed_path.exists()
    assert violations_path.exists()
    relaxed = json.loads(relaxed_path.read_text())
    violations = json.loads(violations_path.read_text())
    assert "selected_routes" in relaxed
    assert "strict_shared_vertices" in violations
    assert all("conflict_type_counts" in item for item in violations["strict_shared_vertices"])
    assert all(
        {"vertex", "involved_edges", "involved_ports", "involved_nodes"} <= set(item)
        for item in report["shared_stub_vertices"]
    )


def test_row_k4_medium_mode_settings_are_bounded_without_running_medium():
    settings = _mode_settings("medium", make_plots=False)
    config = settings["config"]

    assert config.max_routes_per_edge == 50
    assert settings["include_grid_flow_oracle"] is False
    assert settings["include_hotspot_candidates"] is False
    assert settings["max_conflict_pair_checks"] == 500000
    assert settings["max_subset_time_limit_seconds"] == 60
    assert settings["make_plots"] is False
    assert settings["diagnostics_filename"] == "row_k4_diagnostics_medium.json"
    assert settings["log_filename"] == "row_k4_medium.log"


def test_row_k4_plotting_requires_matplotlib_with_clear_error(monkeypatch, tmp_path):
    original_import = builtins.__import__

    def blocked_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "matplotlib" or name.startswith("matplotlib."):
            raise ModuleNotFoundError("No module named 'matplotlib'", name="matplotlib")
        return original_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", blocked_import)

    with pytest.raises(RuntimeError, match="Plotting ROW_K4 diagnostics requires matplotlib"):
        _plot_candidate_routes_debug({}, {}, [], output_path=tmp_path / "unused.png")
