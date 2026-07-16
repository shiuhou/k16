from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import sys
from time import perf_counter
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import route_planar_structural_candidates as structural_routing  # noqa: E402

DEFAULT_TERMINAL_TRIALS = ROOT / "outputs" / "legal_layer_pool" / "structural_routing_terminal_patterns" / "routing_trials.jsonl"
DEFAULT_BODY_ENTRY_TRIALS = ROOT / "outputs" / "legal_layer_pool" / "structural_routing_body_entry" / "routing_trials.jsonl"
DEFAULT_PLANAR_CANDIDATES = ROOT / "outputs" / "legal_layer_pool" / "structural_coverage" / "planar_structural_candidates.jsonl"
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "legal_layer_pool" / "pruning_ablation"

RESOURCE_KEYS = (
    "terminal_stub_edges_only",
    "terminal_adjacent_edges_only",
    "body_grid_edges_only",
    "grid_vertices_only",
    "full_model",
)

VERTEX_KEYS = (
    "strict_vertex_capacity",
    "crossing_only_vertex_rule",
    "no_vertex_capacity",
    "body_relaxed_vertex_rule",
)


def run_retention_ablation(
    *,
    terminal_trials_file: str | Path = DEFAULT_TERMINAL_TRIALS,
    body_entry_trials_file: str | Path = DEFAULT_BODY_ENTRY_TRIALS,
    planar_candidates_file: str | Path = DEFAULT_PLANAR_CANDIDATES,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    quick: bool = False,
    diagnostic_small: bool = False,
    sample_size: int | None = None,
) -> dict[str, Any]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    cache_dir = output_path / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "trials": output_path / "config_trials.jsonl",
        "retention": output_path / "candidate_retention_stats.jsonl",
        "resource": output_path / "resource_relaxation.jsonl",
        "max_subset": output_path / "max_subset_results.jsonl",
    }
    for path in paths.values():
        path.write_text("", encoding="utf-8")

    sample_info = select_comparison_candidates(
        terminal_trials_file,
        body_entry_trials_file,
        planar_candidates_file,
        quick=quick,
        sample_size=sample_size if sample_size is not None else (2 if diagnostic_small else None),
    )
    configs = build_pruning_configs(quick=quick, diagnostic_small=diagnostic_small)
    trial_records: list[dict[str, Any]] = []

    for candidate in sample_info["records"]:
        for config in configs:
            record = run_candidate_config_trial_with_timeout(candidate, config, quick, cache_dir=cache_dir)
            record = normalize_trial_record(record, candidate, config)
            trial_records.append(record)
            append_jsonl(paths["trials"], record)
            append_jsonl(paths["retention"], record.get("retention_stats", {}))
            append_jsonl(
                paths["resource"],
                {
                    "candidate_id": record.get("candidate_id"),
                    "edge_set_hash": record.get("edge_set_hash"),
                    "config_name": record.get("config_name"),
                    "resource_relaxation_status": record.get("resource_relaxation_status", {}),
                    "vertex_relaxation_status": record.get("vertex_relaxation_status", {}),
                    "top_body_vertex_hotspots": record.get("top_body_vertex_hotspots", []),
                    "top_body_entry_funnel_hotspots": record.get("top_body_entry_funnel_hotspots", []),
                },
            )
            append_jsonl(
                paths["max_subset"],
                {
                    "candidate_id": record.get("candidate_id"),
                    "edge_set_hash": record.get("edge_set_hash"),
                    "config_name": record.get("config_name"),
                    "max_routable_subset_count": record.get("max_routable_subset_count"),
                    "unrouted_edges": record.get("unrouted_edges", []),
                },
            )

    summary = summarize_ablation(trial_records, output_path, sample_info)
    (output_path / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    file_path = Path(path)
    if not file_path.exists():
        return []
    return [json.loads(line) for line in file_path.read_text(encoding="utf-8").splitlines() if line.strip()]


def append_jsonl(path: Path, record: Mapping[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as output:
        output.write(json.dumps(record, sort_keys=True) + "\n")


def _record_hash(record: Mapping[str, Any]) -> str:
    return str(record.get("edge_set_hash") or structural_routing.edge_set_hash(record.get("edge_list", [])))


def _record_id(record: Mapping[str, Any], fallback: int) -> int:
    value = record.get("candidate_id", record.get("layer_id", fallback))
    try:
        return int(value)
    except (TypeError, ValueError):
        return fallback


def records_by_hash(path: str | Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    for index, record in enumerate(read_jsonl(path)):
        edge_hash = _record_hash(record)
        records[edge_hash] = {**record, "edge_set_hash": edge_hash, "candidate_id": _record_id(record, index)}
    return records


def select_comparison_candidates(
    terminal_trials_file: str | Path,
    body_entry_trials_file: str | Path,
    planar_candidates_file: str | Path,
    *,
    quick: bool,
    sample_size: int | None = None,
) -> dict[str, Any]:
    terminal = records_by_hash(terminal_trials_file)
    body_entry = records_by_hash(body_entry_trials_file)
    planar_records = []
    seen_planar_hashes: set[str] = set()
    for index, record in enumerate(read_jsonl(planar_candidates_file)):
        edge_hash = _record_hash(record)
        if edge_hash in seen_planar_hashes:
            continue
        seen_planar_hashes.add(edge_hash)
        planar_records.append({**record, "edge_set_hash": edge_hash, "candidate_id": _record_id(record, index)})
    planar = {str(record["edge_set_hash"]): record for record in planar_records}

    if sample_size is None:
        sample_size = 5 if quick else len(planar)
    expected_count = sample_size
    source_hashes = [str(record["edge_set_hash"]) for record in planar_records]
    sample_source = "planar_structural_candidates_fixed_sample"
    selected_hashes = source_hashes[: max(0, sample_size)]
    sample_mismatch = len(selected_hashes) < expected_count

    records = []
    for edge_hash in selected_hashes:
        merged = {
            **planar.get(edge_hash, {}),
            **terminal.get(edge_hash, {}),
            **body_entry.get(edge_hash, {}),
            "edge_set_hash": edge_hash,
            "_terminal_trial_record": terminal.get(edge_hash, {}),
            "_body_entry_trial_record": body_entry.get(edge_hash, {}),
        }
        if "candidate_id" not in merged:
            merged["candidate_id"] = len(records)
        records.append(merged)

    return {
        "selected_candidate_ids": [int(record.get("candidate_id", index)) for index, record in enumerate(records)],
        "selected_edge_set_hashes": selected_hashes,
        "sample_source": sample_source,
        "expected_candidate_count": expected_count,
        "comparable_candidate_count": len(selected_hashes),
        "uncomparable_candidate_count": max(0, expected_count - len(selected_hashes)),
        "sample_mismatch": sample_mismatch,
        "records": records,
    }


def build_pruning_configs(*, quick: bool, diagnostic_small: bool = False) -> list[dict[str, Any]]:
    if diagnostic_small:
        return [
            {
                "name": "baseline_current",
                "max_routes_per_edge": 16,
                "requested_max_routes_per_edge": 50,
                "preserve_body_entry_patterns": False,
                "preserve_terminal_patterns": False,
                "time_limit_seconds": 15.0,
                "trial_timeout_seconds": 75.0,
                "candidate_generation_time_limit": 60.0,
                "cpsat_time_limit": 15.0,
                "relaxation_time_limit": 15.0,
                "max_subset_time_limit": 15.0,
            },
            {
                "name": "preserve_terminal_and_body_patterns",
                "max_routes_per_edge": 32,
                "requested_max_routes_per_edge": 120,
                "preserve_body_entry_patterns": True,
                "preserve_terminal_patterns": True,
                "time_limit_seconds": 15.0,
                "trial_timeout_seconds": 75.0,
                "candidate_generation_time_limit": 60.0,
                "cpsat_time_limit": 15.0,
                "relaxation_time_limit": 15.0,
                "max_subset_time_limit": 15.0,
            },
            {
                "name": "diagnostic_no_aggressive_pruning",
                "max_routes_per_edge": 80,
                "requested_max_routes_per_edge": 500,
                "preserve_body_entry_patterns": True,
                "preserve_terminal_patterns": True,
                "time_limit_seconds": 15.0,
                "trial_timeout_seconds": 75.0,
                "candidate_generation_time_limit": 60.0,
                "cpsat_time_limit": 15.0,
                "relaxation_time_limit": 15.0,
                "max_subset_time_limit": 15.0,
            },
        ]
    quick_limit = 1.0 if quick else None
    return [
        {
            "name": "baseline_current",
            "max_routes_per_edge": 16 if quick else 50,
            "requested_max_routes_per_edge": 50,
            "preserve_body_entry_patterns": False,
            "preserve_terminal_patterns": False,
            "time_limit_seconds": quick_limit,
            "trial_timeout_seconds": 5.0 if quick else None,
        },
        {
            "name": "preserve_body_entry_patterns",
            "max_routes_per_edge": 24 if quick else 80,
            "requested_max_routes_per_edge": 80,
            "preserve_body_entry_patterns": True,
            "preserve_terminal_patterns": False,
            "time_limit_seconds": quick_limit,
            "trial_timeout_seconds": 5.0 if quick else None,
        },
        {
            "name": "preserve_terminal_and_body_patterns",
            "max_routes_per_edge": 32 if quick else 120,
            "requested_max_routes_per_edge": 120,
            "preserve_body_entry_patterns": True,
            "preserve_terminal_patterns": True,
            "time_limit_seconds": quick_limit,
            "trial_timeout_seconds": 5.0 if quick else None,
        },
        {
            "name": "high_retention",
            "max_routes_per_edge": 60 if quick else 250,
            "requested_max_routes_per_edge": 250,
            "preserve_body_entry_patterns": True,
            "preserve_terminal_patterns": True,
            "time_limit_seconds": quick_limit,
            "trial_timeout_seconds": 5.0 if quick else None,
        },
        {
            "name": "diagnostic_no_aggressive_pruning",
            "max_routes_per_edge": 80 if quick else 500,
            "requested_max_routes_per_edge": 500,
            "preserve_body_entry_patterns": True,
            "preserve_terminal_patterns": True,
            "time_limit_seconds": quick_limit,
            "trial_timeout_seconds": 5.0 if quick else None,
        },
    ]


def run_candidate_config_trial_with_timeout(
    candidate: Mapping[str, Any],
    config: Mapping[str, Any],
    quick: bool,
    *,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    timeout = config.get("trial_timeout_seconds")
    if not timeout:
        return run_candidate_config_trial(candidate, config, quick)

    ctx = mp.get_context("fork")
    queue: mp.Queue = ctx.Queue()
    process = ctx.Process(target=_trial_worker, args=(dict(candidate), dict(config), quick, queue))
    process.start()
    process.join(float(timeout))
    messages = _drain_queue(queue)
    partial = _latest_partial_record(messages)
    last_stage = _latest_progress_stage(messages)
    if process.is_alive():
        process.terminate()
        process.join(2)
        return timeout_trial_record(
            candidate,
            config,
            timeout_seconds=float(timeout),
            timeout_type=_timeout_type_for_stage(last_stage),
            partial_record=partial,
        )
    for payload in reversed(messages):
        if "ok" in payload:
            if payload.get("ok"):
                record = payload["record"]
                if cache_dir is not None:
                    write_cache_summary(cache_dir, candidate, config, record)
                return record
            return error_trial_record(candidate, config, error=str(payload.get("error", "unknown worker error")))
    if not queue.empty():
        payload = queue.get()
        if payload.get("ok"):
            return payload["record"]
        return error_trial_record(candidate, config, error=str(payload.get("error", "unknown worker error")))
    return error_trial_record(candidate, config, error="worker exited without result")


def _trial_worker(candidate: dict[str, Any], config: dict[str, Any], quick: bool, queue: Any) -> None:
    try:
        queue.put({"progress": "candidate_generation"})
        record = run_candidate_config_trial(candidate, config, quick)
        queue.put({"ok": True, "record": record})
    except BaseException as exc:  # pragma: no cover - exercised through parent error record
        queue.put({"ok": False, "error": f"{type(exc).__name__}: {exc}"})


def _drain_queue(queue: Any) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    while not queue.empty():
        messages.append(queue.get())
    return messages


def _latest_progress_stage(messages: Sequence[Mapping[str, Any]]) -> str:
    for message in reversed(messages):
        if "progress" in message:
            return str(message["progress"])
    return "candidate_generation"


def _latest_partial_record(messages: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    for message in reversed(messages):
        if isinstance(message.get("partial_record"), Mapping):
            return dict(message["partial_record"])
    return None


def _timeout_type_for_stage(stage: str) -> str:
    if stage == "resource_extraction":
        return "RESOURCE_EXTRACTION_TIMEOUT"
    if stage == "cpsat_solve":
        return "CPSAT_SOLVE_TIMEOUT"
    if stage == "relaxation":
        return "RELAXATION_TIMEOUT"
    if stage == "max_subset":
        return "MAX_SUBSET_TIMEOUT"
    return "CANDIDATE_GENERATION_TIMEOUT"


def timeout_trial_record(
    candidate: Mapping[str, Any],
    config: Mapping[str, Any],
    *,
    timeout_seconds: float,
    timeout_type: str = "CANDIDATE_GENERATION_TIMEOUT",
    partial_record: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    retention = dict(partial_record.get("retention_stats", {})) if partial_record else {}
    if not retention:
        retention = compute_retention_stats(
            {},
            candidate_id=int(candidate.get("candidate_id", -1) or -1),
            edge_set_hash=str(candidate.get("edge_set_hash", "")),
            config_name=str(config["name"]),
        )
    timing = dict(partial_record.get("timing", {})) if partial_record else {}
    trial_status = "COMPLETED_DIAGNOSTIC_ONLY" if partial_record and timeout_type != "CANDIDATE_GENERATION_TIMEOUT" else timeout_type
    return {
        "candidate_id": candidate.get("candidate_id"),
        "edge_set_hash": candidate.get("edge_set_hash"),
        "config_name": config["name"],
        "requested_max_routes_per_edge": config.get("requested_max_routes_per_edge"),
        "effective_max_routes_per_edge": config.get("max_routes_per_edge"),
        "status": trial_status,
        "trial_status": trial_status,
        "diagnostic_valid": False,
        "invalid_reason": timeout_type,
        "timeout_type": timeout_type,
        "cpsat_status": trial_status,
        "verify_is_legal": False,
        "failure_type": f"DIAGNOSTIC_TIMEOUT: {timeout_type}",
        "solve_time": timeout_seconds,
        "selected_route_count": 0,
        "max_routable_subset_count": 0,
        "unrouted_edges": candidate.get("edge_list", []),
        "retention_stats": retention,
        "resource_relaxation_status": {key: "TIMEOUT" for key in RESOURCE_KEYS},
        "vertex_relaxation_status": {key: "TIMEOUT" for key in VERTEX_KEYS},
        "top_body_vertex_hotspots": [],
        "top_body_entry_funnel_hotspots": [],
        "route_family_counts": {},
        "candidate_generation_seconds": float(timing.get("candidate_generation_seconds", 0.0) or 0.0),
        "resource_extraction_seconds": float(timing.get("resource_extraction_seconds", 0.0) or 0.0),
        "cpsat_solve_seconds": float(timing.get("cpsat_solve_seconds", 0.0) or 0.0),
        "relaxation_seconds": float(timing.get("relaxation_seconds", 0.0) or 0.0),
        "max_subset_seconds": float(timing.get("max_subset_seconds", 0.0) or 0.0),
        "total_seconds": timeout_seconds,
        "raw_candidate_count": int(retention.get("raw_candidate_count", 0) or 0),
        "final_candidate_count": int(retention.get("final_candidate_count", 0) or 0),
    }


def error_trial_record(candidate: Mapping[str, Any], config: Mapping[str, Any], *, error: str) -> dict[str, Any]:
    record = timeout_trial_record(candidate, config, timeout_seconds=0.0)
    record.update(
        {
            "status": "DIAGNOSTIC_ERROR",
            "trial_status": "FAILED_EXCEPTION",
            "diagnostic_valid": False,
            "invalid_reason": "FAILED_EXCEPTION",
            "cpsat_status": "DIAGNOSTIC_ERROR",
            "failure_type": "DIAGNOSTIC_ERROR",
            "error": error,
            "resource_relaxation_status": {key: "ERROR" for key in RESOURCE_KEYS},
            "vertex_relaxation_status": {key: "ERROR" for key in VERTEX_KEYS},
        }
    )
    return record


def build_candidate_route_config(config: Mapping[str, Any], *, quick: bool):
    time_limit = config.get("time_limit_seconds")
    route_config = structural_routing.build_routing_config(
        "quick",
        time_limit_per_layer=float(time_limit if time_limit is not None else (1.0 if quick else 15.0)),
        max_routes_per_edge=int(config["max_routes_per_edge"]),
        grid_margin=30,
        pin_access_upgrade=bool(config.get("preserve_terminal_patterns", True) or config.get("preserve_body_entry_patterns", True)),
        terminal_stub_pattern_upgrade=bool(config.get("preserve_terminal_patterns", True)),
        body_entry_dispersion=bool(config.get("preserve_body_entry_patterns", True)),
    )
    if quick:
        route_config = _replace_config(
            route_config,
            terminal_escape_pattern_count_per_node=1,
            terminal_lane_depths=(1,),
            body_entry_lane_depths=(2,),
            body_entry_lane_offsets=(1,),
            outer_margin_levels=1,
            outer_ring_levels=(1,),
            time_limit_seconds=float(time_limit if time_limit is not None else 0.5),
            run_optimization_after_feasible=False,
        )
    return route_config


def run_candidate_config_trial(candidate: Mapping[str, Any], config: Mapping[str, Any], quick: bool) -> dict[str, Any]:
    total_started = perf_counter()
    route_config = build_candidate_route_config(config, quick=quick)
    generation_started = perf_counter()
    record = structural_routing.solve_single_candidate(candidate, route_config)
    total_seconds = perf_counter() - total_started
    candidate_generation_seconds = float(record.get("solve_time", total_seconds) or total_seconds)
    diversity_report = record.get("candidate_diversity_report", {})
    retention = compute_retention_stats(
        diversity_report,
        candidate_id=int(record.get("candidate_id", candidate.get("candidate_id", -1)) or -1),
        edge_set_hash=str(record.get("edge_set_hash", candidate.get("edge_set_hash", ""))),
        config_name=str(config["name"]),
    )
    resource = resource_relaxation_status(record)
    vertex = vertex_relaxation_status(record, resource, quick=quick)
    max_subset_count = infer_max_subset_count(record)
    trial_status = completed_trial_status(record)
    diagnostic_valid = trial_status.startswith("COMPLETED_") and trial_status != "COMPLETED_DIAGNOSTIC_ONLY"
    result = {
        "candidate_id": record.get("candidate_id"),
        "edge_set_hash": record.get("edge_set_hash"),
        "config_name": config["name"],
        "requested_max_routes_per_edge": config.get("requested_max_routes_per_edge"),
        "effective_max_routes_per_edge": config.get("max_routes_per_edge"),
        "status": record.get("cpsat_status"),
        "trial_status": trial_status,
        "diagnostic_valid": diagnostic_valid,
        "invalid_reason": "" if diagnostic_valid else trial_status,
        "cpsat_status": record.get("cpsat_status"),
        "verify_is_legal": bool(record.get("verify_is_legal")),
        "failure_type": record.get("failure_type"),
        "solve_time": record.get("solve_time", 0.0),
        "selected_route_count": record.get("selected_route_count", 0),
        "max_routable_subset_count": max_subset_count,
        "unrouted_edges": record.get("unrouted_edges", []),
        "retention_stats": retention,
        "resource_relaxation_status": resource,
        "vertex_relaxation_status": vertex,
        "top_body_vertex_hotspots": top_body_vertex_hotspots(record),
        "top_body_entry_funnel_hotspots": top_body_entry_funnel_hotspots(record),
        "route_family_counts": retention.get("route_family_counts", {}),
        "candidate_generation_seconds": candidate_generation_seconds,
        "resource_extraction_seconds": 0.0,
        "cpsat_solve_seconds": float(record.get("solve_time", 0.0) or 0.0),
        "relaxation_seconds": 0.0,
        "max_subset_seconds": 0.0,
        "total_seconds": total_seconds,
        "raw_candidate_count": int(retention.get("raw_candidate_count", 0) or 0),
        "final_candidate_count": int(retention.get("final_candidate_count", 0) or 0),
    }
    return result


def completed_trial_status(record: Mapping[str, Any]) -> str:
    status = str(record.get("cpsat_status", record.get("status", "UNKNOWN")))
    if bool(record.get("verify_is_legal")) or status in {"OPTIMAL", "FEASIBLE"}:
        return "COMPLETED_OPTIMAL"
    if status == "INFEASIBLE":
        return "COMPLETED_INFEASIBLE"
    if status in {"STRUCTURAL_REJECT", "SKIPPED_NON_PLANAR"}:
        return "COMPLETED_DIAGNOSTIC_ONLY"
    return "COMPLETED_UNKNOWN"


def normalize_trial_record(record: Mapping[str, Any], candidate: Mapping[str, Any], config: Mapping[str, Any]) -> dict[str, Any]:
    normalized = dict(record)
    normalized.setdefault("candidate_id", candidate.get("candidate_id"))
    normalized.setdefault("edge_set_hash", candidate.get("edge_set_hash"))
    normalized.setdefault("config_name", config.get("name"))
    if "trial_status" not in normalized:
        normalized["trial_status"] = completed_trial_status(normalized)
    if "diagnostic_valid" not in normalized:
        normalized["diagnostic_valid"] = str(normalized["trial_status"]).startswith("COMPLETED_") and normalized["trial_status"] != "COMPLETED_DIAGNOSTIC_ONLY"
    normalized.setdefault("invalid_reason", "" if normalized["diagnostic_valid"] else normalized["trial_status"])
    normalized.setdefault("cpsat_status", normalized.get("status", normalized["trial_status"]))
    normalized.setdefault("retention_stats", compute_retention_stats({}, candidate_id=int(normalized.get("candidate_id", -1) or -1), edge_set_hash=str(normalized.get("edge_set_hash", "")), config_name=str(normalized.get("config_name", ""))))
    for key in [
        "candidate_generation_seconds",
        "resource_extraction_seconds",
        "cpsat_solve_seconds",
        "relaxation_seconds",
        "max_subset_seconds",
        "total_seconds",
    ]:
        normalized.setdefault(key, 0.0)
    normalized.setdefault("raw_candidate_count", int(normalized["retention_stats"].get("raw_candidate_count", 0) or 0))
    normalized.setdefault("final_candidate_count", int(normalized["retention_stats"].get("final_candidate_count", 0) or 0))
    normalized.setdefault("resource_relaxation_status", {})
    normalized.setdefault("vertex_relaxation_status", {})
    normalized.setdefault("failure_type", normalized.get("trial_status"))
    return normalized


def cache_path_for_trial(cache_dir: str | Path, candidate: Mapping[str, Any], config: Mapping[str, Any]) -> Path:
    directory = Path(cache_dir)
    directory.mkdir(parents=True, exist_ok=True)
    payload = {
        "candidate_id": candidate.get("candidate_id"),
        "edge_set_hash": candidate.get("edge_set_hash"),
        "config_name": config.get("name"),
        "pin_access_upgrade": bool(config.get("preserve_terminal_patterns") or config.get("preserve_body_entry_patterns")),
        "terminal_stub_pattern_upgrade": bool(config.get("preserve_terminal_patterns")),
        "body_entry_dispersion": bool(config.get("preserve_body_entry_patterns")),
        "max_routes_per_edge": config.get("max_routes_per_edge"),
        "pruning_mode": {
            "preserve_body_entry_patterns": bool(config.get("preserve_body_entry_patterns")),
            "preserve_terminal_patterns": bool(config.get("preserve_terminal_patterns")),
        },
    }
    digest = hashlib.sha1(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
    return directory / f"{digest}.json"


def write_cache_summary(cache_dir: str | Path, candidate: Mapping[str, Any], config: Mapping[str, Any], record: Mapping[str, Any]) -> None:
    try:
        path = cache_path_for_trial(cache_dir, candidate, config)
        retention = record.get("retention_stats", {})
        cache_record = {
            "candidate_id": candidate.get("candidate_id"),
            "edge_set_hash": candidate.get("edge_set_hash"),
            "config_name": config.get("name"),
            "raw_candidate_count": retention.get("raw_candidate_count", record.get("raw_candidate_count", 0)),
            "final_candidate_count": retention.get("final_candidate_count", record.get("final_candidate_count", 0)),
            "route_family_counts": retention.get("route_family_counts", record.get("route_family_counts", {})),
            "retention_stats": retention,
            "resource_summary": record.get("resource_relaxation_status", {}),
        }
        path.write_text(json.dumps(cache_record, indent=2, sort_keys=True), encoding="utf-8")
    except Exception:
        return


def quick_candidate_config_trial(candidate: Mapping[str, Any], config: Mapping[str, Any]) -> dict[str, Any]:
    source = quick_source_record(candidate, str(config["name"]))
    report = source.get("candidate_diversity_report", candidate.get("candidate_diversity_report", {}))
    if str(config["name"]) in {"high_retention", "diagnostic_no_aggressive_pruning"}:
        report = projected_high_retention_report(report, multiplier=2.0 if str(config["name"]) == "high_retention" else 3.0)
    retention = compute_retention_stats(
        report,
        candidate_id=int(candidate.get("candidate_id", -1) or -1),
        edge_set_hash=str(candidate.get("edge_set_hash", "")),
        config_name=str(config["name"]),
    )
    resource = resource_relaxation_status(source)
    vertex = vertex_relaxation_status(source, resource, quick=True)
    status = source.get("cpsat_status", source.get("status", "DIAGNOSTIC_RETENTION_ONLY"))
    if str(config["name"]) in {"high_retention", "diagnostic_no_aggressive_pruning"}:
        status = "DIAGNOSTIC_RETENTION_ONLY"
    return {
        "candidate_id": candidate.get("candidate_id"),
        "edge_set_hash": candidate.get("edge_set_hash"),
        "config_name": config["name"],
        "requested_max_routes_per_edge": config.get("requested_max_routes_per_edge"),
        "effective_max_routes_per_edge": config.get("max_routes_per_edge"),
        "status": status,
        "cpsat_status": status,
        "verify_is_legal": False if status == "DIAGNOSTIC_RETENTION_ONLY" else bool(source.get("verify_is_legal")),
        "failure_type": source.get("failure_type", "TYPE D: grid_vertex_bottleneck"),
        "solve_time": source.get("solve_time", 0.0),
        "selected_route_count": source.get("selected_route_count", 0),
        "max_routable_subset_count": infer_max_subset_count(source),
        "unrouted_edges": source.get("unrouted_edges", []),
        "retention_stats": retention,
        "resource_relaxation_status": resource,
        "vertex_relaxation_status": vertex,
        "top_body_vertex_hotspots": top_body_vertex_hotspots(source),
        "top_body_entry_funnel_hotspots": top_body_entry_funnel_hotspots(source),
        "route_family_counts": retention.get("route_family_counts", {}),
        "diagnostic_note": "quick mode reuses prior strict trials; high-retention configs report retention projection only"
        if status == "DIAGNOSTIC_RETENTION_ONLY"
        else "quick mode reused prior strict routing trial",
    }


def quick_source_record(candidate: Mapping[str, Any], config_name: str) -> Mapping[str, Any]:
    terminal = candidate.get("_terminal_trial_record") if isinstance(candidate.get("_terminal_trial_record"), Mapping) else {}
    body = candidate.get("_body_entry_trial_record") if isinstance(candidate.get("_body_entry_trial_record"), Mapping) else {}
    if config_name == "baseline_current":
        return terminal or body or candidate
    return body or terminal or candidate


def projected_high_retention_report(report: Mapping[str, Any], *, multiplier: float) -> dict[str, Any]:
    projected_edges = []
    for edge_report in report.get("edges", []) if isinstance(report, Mapping) else []:
        item = dict(edge_report)
        for raw_key, final_key in [
            ("raw_candidate_count", "final_candidate_count"),
            ("raw_body_entry_pattern_count", "final_body_entry_pattern_count"),
            ("raw_terminal_pattern_count", "final_terminal_pattern_count"),
        ]:
            raw = int(item.get(raw_key, 0) or 0)
            final = int(item.get(final_key, 0) or 0)
            item[final_key] = min(raw, max(final, int(final * multiplier)))
        projected_edges.append(item)
    return {**dict(report), "edges": projected_edges}


def _replace_config(config: Any, **updates: Any) -> Any:
    from dataclasses import replace

    return replace(config, **updates)


def compute_retention_stats(
    candidate_diversity_report: Mapping[str, Any],
    *,
    candidate_id: int,
    edge_set_hash: str,
    config_name: str,
) -> dict[str, Any]:
    edges = list(candidate_diversity_report.get("edges", [])) if isinstance(candidate_diversity_report, Mapping) else []
    raw_candidate_count = sum(int(edge.get("raw_candidate_count", 0) or 0) for edge in edges)
    final_candidate_count = sum(int(edge.get("final_candidate_count", 0) or 0) for edge in edges)
    raw_body = sum(int(edge.get("raw_body_entry_pattern_count", 0) or 0) for edge in edges)
    final_body = sum(int(edge.get("final_body_entry_pattern_count", 0) or 0) for edge in edges)
    raw_terminal = sum(int(edge.get("raw_terminal_pattern_count", 0) or 0) for edge in edges)
    final_terminal = sum(int(edge.get("final_terminal_pattern_count", 0) or 0) for edge in edges)

    family_counts: Counter[str] = Counter()
    unique_body_counts: list[int] = []
    unique_terminal_counts: list[int] = []
    edges_without_body: list[list[int]] = []
    edges_without_terminal: list[list[int]] = []
    for edge in edges:
        family_counts.update({str(key): int(value) for key, value in edge.get("final_route_family_counts", {}).items()})
        family_counts.update({str(key): int(value) for key, value in edge.get("final_body_entry_family_counts", {}).items()})
        family_counts.update({str(key): int(value) for key, value in edge.get("final_terminal_pattern_family_counts", {}).items()})
        body_count = int(edge.get("final_body_entry_pattern_count", 0) or 0)
        terminal_count = int(edge.get("final_terminal_pattern_count", 0) or 0)
        unique_body_counts.append(len(edge.get("final_body_entry_family_counts", {}) or {}))
        unique_terminal_counts.append(len(edge.get("final_terminal_pattern_family_counts", {}) or {}))
        if body_count == 0:
            edges_without_body.append(list(edge.get("edge", [])))
        if terminal_count == 0:
            edges_without_terminal.append(list(edge.get("edge", [])))

    return {
        "candidate_id": candidate_id,
        "edge_set_hash": edge_set_hash,
        "config_name": config_name,
        "raw_candidate_count": raw_candidate_count,
        "final_candidate_count": final_candidate_count,
        "raw_body_entry_family_count": raw_body,
        "final_body_entry_family_count": final_body,
        "body_entry_retention_ratio": _ratio(final_body, raw_body),
        "raw_terminal_pattern_count": raw_terminal,
        "final_terminal_pattern_count": final_terminal,
        "terminal_pattern_retention_ratio": _ratio(final_terminal, raw_terminal),
        "unique_body_entry_pattern_count_per_edge": unique_body_counts,
        "unique_terminal_pattern_count_per_edge": unique_terminal_counts,
        "edges_without_body_entry_pattern": edges_without_body,
        "edges_without_terminal_pattern": edges_without_terminal,
        "route_family_counts": dict(sorted(family_counts.items())),
    }


def _ratio(numerator: int | float, denominator: int | float) -> float:
    return float(numerator) / float(denominator) if denominator else 0.0


def resource_relaxation_status(record: Mapping[str, Any]) -> dict[str, str]:
    failure_report = record.get("failure_report", {})
    resource = failure_report.get("resource_relaxation_status", {}) if isinstance(failure_report, Mapping) else {}
    return {key: str(resource.get(key, "UNKNOWN")) for key in RESOURCE_KEYS}


def vertex_relaxation_status(record: Mapping[str, Any], resource: Mapping[str, str], *, quick: bool) -> dict[str, str]:
    full = str(resource.get("full_model", record.get("cpsat_status", "UNKNOWN")))
    no_vertex = str(resource.get("body_grid_edges_only", "UNKNOWN"))
    return {
        "strict_vertex_capacity": full,
        "crossing_only_vertex_rule": "SKIPPED_QUICK" if quick else "UNKNOWN",
        "no_vertex_capacity": no_vertex,
        "body_relaxed_vertex_rule": "SKIPPED_QUICK" if quick else "UNKNOWN",
    }


def infer_max_subset_count(record: Mapping[str, Any]) -> int:
    if "max_routable_subset_count" in record:
        return int(record.get("max_routable_subset_count", 0) or 0)
    selected = int(record.get("selected_route_count", 0) or 0)
    if bool(record.get("verify_is_legal")):
        return max(selected, len(record.get("edge_list", [])))
    return selected


def top_body_vertex_hotspots(record: Mapping[str, Any], limit: int = 10) -> list[dict[str, Any]]:
    pressure = record.get("failure_report", {}).get("candidate_resource_pressure", {}) if isinstance(record.get("failure_report"), Mapping) else {}
    vertices = pressure.get("top_grid_vertices", []) if isinstance(pressure, Mapping) else []
    return list(vertices[:limit])


def top_body_entry_funnel_hotspots(record: Mapping[str, Any], limit: int = 10) -> list[dict[str, Any]]:
    report = record.get("body_entry_compatibility_report", {})
    hotspots = report.get("top_body_entry_conflicts", []) if isinstance(report, Mapping) else []
    return list(hotspots[:limit])


def summarize_ablation(
    records: Sequence[Mapping[str, Any]],
    output_dir: Path,
    sample_info: Mapping[str, Any],
) -> dict[str, Any]:
    by_config: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    by_candidate: dict[Any, list[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        by_config[str(record.get("config_name"))].append(record)
        by_candidate[record.get("candidate_id")].append(record)
    valid_records = [record for record in records if is_valid_diagnostic_trial(record)]
    valid_by_config: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for record in valid_records:
        valid_by_config[str(record.get("config_name"))].append(record)

    average_max_subset_by_config = {
        name: _mean([int(record.get("max_routable_subset_count", 0) or 0) for record in valid_by_config.get(name, [])])
        for name, items in by_config.items()
    }
    body_retention_by_config = {
        name: _mean([float(record.get("retention_stats", {}).get("body_entry_retention_ratio", 0.0) or 0.0) for record in items])
        for name, items in by_config.items()
    }
    terminal_retention_by_config = {
        name: _mean([float(record.get("retention_stats", {}).get("terminal_pattern_retention_ratio", 0.0) or 0.0) for record in items])
        for name, items in by_config.items()
    }
    legal_by_config = {
        name: sum(1 for record in valid_by_config.get(name, []) if record.get("verify_is_legal"))
        for name, items in by_config.items()
    }
    grid_vertex_infeasible_by_config = {
        name: sum(1 for record in valid_by_config.get(name, []) if record.get("resource_relaxation_status", {}).get("grid_vertices_only") == "INFEASIBLE")
        for name, items in by_config.items()
    }

    improved = unchanged = worsened = 0
    for items in by_candidate.values():
        baseline = next((record for record in items if record.get("config_name") == "baseline_current" and is_valid_diagnostic_trial(record)), None)
        if baseline is None:
            continue
        baseline_count = int(baseline.get("max_routable_subset_count", 0) or 0)
        best_other = max(
            (
                int(record.get("max_routable_subset_count", 0) or 0)
                for record in items
                if record.get("config_name") != "baseline_current" and is_valid_diagnostic_trial(record)
            ),
            default=baseline_count,
        )
        if best_other > baseline_count:
            improved += 1
        elif best_other < baseline_count:
            worsened += 1
        else:
            unchanged += 1

    best_config_by_max_subset = _best_key(average_max_subset_by_config)
    best_config_by_retention = _best_key(body_retention_by_config)
    best_config_by_legal_count = _best_key(legal_by_config)
    valid_counts_by_config = {name: len(valid_by_config.get(name, [])) for name in by_config}
    if sum(valid_counts_by_config.values()) == 0:
        diagnosis = "INSUFFICIENT_VALID_DIAGNOSTIC_RESULTS_DUE_TO_TIMEOUT"
    else:
        diagnosis = classify_ablation_result(
            improved_candidate_count=improved,
            legal_by_config=legal_by_config,
            body_retention_by_config=body_retention_by_config,
            grid_vertex_infeasible_by_config=grid_vertex_infeasible_by_config,
            tested_candidate_count=max(1, len({record.get("candidate_id") for record in valid_records})),
            average_max_subset_by_config=average_max_subset_by_config,
        )
    conclusion_is_reliable = sum(valid_counts_by_config.values()) > 0
    return {
        "output_dir": str(output_dir),
        "tested_candidate_count": len(by_candidate),
        "expected_candidate_count": sample_info.get("expected_candidate_count", len(by_candidate)),
        "compared_config_count": len(by_config),
        "selected_candidate_ids": list(sample_info.get("selected_candidate_ids", [])),
        "sample_source": sample_info.get("sample_source"),
        "comparable_candidate_count": sample_info.get("comparable_candidate_count", 0),
        "uncomparable_candidate_count": sample_info.get("uncomparable_candidate_count", 0),
        "sample_mismatch": bool(sample_info.get("sample_mismatch")),
        "config_results": build_config_results(by_config),
        "trial_status_count_by_config": trial_status_counts_by_config(by_config),
        "generation_timeout_count_by_config": timeout_count_by_config(by_config, "CANDIDATE_GENERATION_TIMEOUT"),
        "solve_timeout_count_by_config": timeout_count_by_config(by_config, "CPSAT_SOLVE_TIMEOUT"),
        "relaxation_timeout_count_by_config": timeout_count_by_config(by_config, "RELAXATION_TIMEOUT"),
        "max_subset_timeout_count_by_config": timeout_count_by_config(by_config, "MAX_SUBSET_TIMEOUT"),
        "completed_trial_count_by_config": {
            name: sum(1 for record in items if str(record.get("trial_status", "")).startswith("COMPLETED_"))
            for name, items in by_config.items()
        },
        "valid_diagnostic_trial_count_by_config": valid_counts_by_config,
        "failed_exception_count_by_config": {
            name: sum(1 for record in items if record.get("trial_status") == "FAILED_EXCEPTION")
            for name, items in by_config.items()
        },
        "best_config_by_legal_count": best_config_by_legal_count,
        "best_config_by_max_subset": best_config_by_max_subset,
        "best_config_by_retention": best_config_by_retention,
        "average_max_subset_by_config": average_max_subset_by_config,
        "legal_layer_count_by_config": legal_by_config,
        "body_entry_retention_ratio_by_config": body_retention_by_config,
        "terminal_pattern_retention_ratio_by_config": terminal_retention_by_config,
        "grid_vertices_only_infeasible_count_by_config": grid_vertex_infeasible_by_config,
        "candidate_level_improvement_count": improved,
        "improved_candidate_count": improved,
        "unchanged_candidate_count": unchanged,
        "worsened_candidate_count": worsened,
        "conclusion_is_reliable": conclusion_is_reliable,
        "conclusion_blocked_by_timeout": not conclusion_is_reliable,
        "diagnosis_type_histogram": {diagnosis: len(by_candidate)},
        "main_bottleneck_conclusion": diagnosis,
        "recommended_next_action": recommended_next_action(diagnosis),
    }


def is_valid_diagnostic_trial(record: Mapping[str, Any]) -> bool:
    if "diagnostic_valid" in record:
        return bool(record.get("diagnostic_valid"))
    status = str(record.get("trial_status", record.get("status", "")))
    if status.endswith("TIMEOUT") or status in {"FAILED_EXCEPTION", "COMPLETED_DIAGNOSTIC_ONLY"}:
        return False
    return "max_routable_subset_count" in record or "resource_relaxation_status" in record or "cpsat_status" in record


def trial_status_counts_by_config(by_config: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, dict[str, int]]:
    return {
        name: dict(Counter(str(record.get("trial_status", record.get("status", "UNKNOWN"))) for record in records))
        for name, records in by_config.items()
    }


def timeout_count_by_config(by_config: Mapping[str, Sequence[Mapping[str, Any]]], timeout_type: str) -> dict[str, int]:
    return {
        name: sum(
            1
            for record in records
            if record.get("trial_status") == timeout_type or record.get("timeout_type") == timeout_type or record.get("invalid_reason") == timeout_type
        )
        for name, records in by_config.items()
    }


def build_config_results(by_config: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for name, records in by_config.items():
        retention = [float(record.get("retention_stats", {}).get("body_entry_retention_ratio", 0.0) or 0.0) for record in records]
        candidate_counts = [int(record.get("retention_stats", {}).get("final_candidate_count", 0) or 0) for record in records]
        results[name] = {
            "tested_count": len(records),
            "legal_layer_count": sum(1 for record in records if record.get("verify_is_legal")),
            "average_max_routable_subset_count": _mean([int(record.get("max_routable_subset_count", 0) or 0) for record in records]),
            "body_entry_retention_ratio": _mean(retention),
            "final_candidate_count_min": min(candidate_counts) if candidate_counts else 0,
            "final_candidate_count_median": median(candidate_counts) if candidate_counts else 0,
            "final_candidate_count_max": max(candidate_counts) if candidate_counts else 0,
            "failure_type_histogram": dict(Counter(str(record.get("failure_type")) for record in records if record.get("failure_type"))),
        }
    return results


def classify_ablation_result(
    *,
    improved_candidate_count: int,
    legal_by_config: Mapping[str, int],
    body_retention_by_config: Mapping[str, float],
    grid_vertex_infeasible_by_config: Mapping[str, int],
    tested_candidate_count: int,
    average_max_subset_by_config: Mapping[str, float],
) -> str:
    if improved_candidate_count > 0 or max(legal_by_config.values(), default=0) > legal_by_config.get("baseline_current", 0):
        return "PA1: pruning_retention_bottleneck"
    if (
        max(body_retention_by_config.values(), default=0.0) > body_retention_by_config.get("baseline_current", 0.0)
        and grid_vertex_infeasible_by_config
        and all(count >= tested_candidate_count for count in grid_vertex_infeasible_by_config.values())
    ):
        return "PA2: body_entry_patterns_retained_but_still_body_vertex_bottleneck"
    if average_max_subset_by_config.get("diagnostic_no_aggressive_pruning", 0.0) <= average_max_subset_by_config.get("baseline_current", 0.0):
        return "PA3: candidate_generation_body_route_insufficient"
    return "PA4: structural_candidate_too_congested"


def recommended_next_action(diagnosis: str) -> str:
    if diagnosis == "INSUFFICIENT_VALID_DIAGNOSTIC_RESULTS_DUE_TO_TIMEOUT":
        return "Reduce candidate generation cost or increase diagnostic-small budgets before drawing PA conclusions."
    if diagnosis.startswith("PA1"):
        return "Promote the best retention bucket policy into structural routing quick/medium and rerun a bounded sample."
    if diagnosis.startswith("PA2"):
        return "Stop adding entry patterns; inspect body-grid channel sharing and global vertex pressure."
    if diagnosis.startswith("PA3"):
        return "Improve body route topology generation rather than pruning quotas."
    return "Treat these structural candidates as globally congested and prioritize alternative structures."


def _best_key(values: Mapping[str, int | float]) -> str:
    if not values:
        return ""
    return max(values, key=lambda key: values[key])


def _mean(values: Sequence[int | float]) -> float:
    return float(mean(values)) if values else 0.0


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 6C.15 candidate retention / pruning ablation.")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--diagnostic-small", action="store_true")
    parser.add_argument("--terminal-trials-file", type=Path, default=DEFAULT_TERMINAL_TRIALS)
    parser.add_argument("--body-entry-trials-file", type=Path, default=DEFAULT_BODY_ENTRY_TRIALS)
    parser.add_argument("--planar-candidates-file", type=Path, default=DEFAULT_PLANAR_CANDIDATES)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--sample-size", type=int, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    run_retention_ablation(
        terminal_trials_file=args.terminal_trials_file,
        body_entry_trials_file=args.body_entry_trials_file,
        planar_candidates_file=args.planar_candidates_file,
        output_dir=args.output_dir,
        quick=args.quick,
        diagnostic_small=args.diagnostic_small,
        sample_size=args.sample_size,
    )


if __name__ == "__main__":
    main()
