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

from experiments import generate_template_legal_layers as template  # noqa: E402
from k16_router.planarity import check_layer_planarity  # noqa: E402
from k16_router.problem import GRID_COORDS, K16_EDGE_LIST  # noqa: E402

Edge = tuple[int, int]

DEFAULT_KNOWN_GOOD = ROOT / "outputs" / "legal_layer_pool" / "calibration" / "known_good_layers.jsonl"
DEFAULT_C63_PATHS = [
    ROOT / "outputs" / "overnight" / "gated_degree_preserving_smoke_20260706_140119" / "legal_layers.jsonl",
    ROOT / "outputs" / "overnight" / "gated_degree_preserving_smoke_20260706_140119" / "gate1_template_quick" / "layer_pool_trials.jsonl",
]
DEFAULT_C64_PATH = ROOT / "outputs" / "overnight" / "gated_c64_smoke" / "legal_layers.jsonl"
DEFAULT_SATURATION_CANDIDATES = ROOT / "outputs" / "legal_layer_pool" / "saturation" / "candidate_trials.jsonl"
DEFAULT_SATURATION_LEGAL = ROOT / "outputs" / "legal_layer_pool" / "saturation" / "legal_layers.jsonl"


def run_audit(
    *,
    known_good_file: str | Path = DEFAULT_KNOWN_GOOD,
    c63_legal_file: str | Path | None = None,
    c64_legal_file: str | Path = DEFAULT_C64_PATH,
    saturation_candidates_file: str | Path = DEFAULT_SATURATION_CANDIDATES,
    saturation_legal_file: str | Path = DEFAULT_SATURATION_LEGAL,
    output_dir: str | Path = ROOT / "outputs" / "legal_layer_pool" / "audit",
) -> dict[str, Any]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    known_good_records = _load_legal_records(Path(known_good_file), dataset="known_good")
    c63_source = _resolve_c63_path(c63_legal_file)
    c63_records = _load_legal_records(c63_source, dataset="c63") if c63_source else []
    c64_records = _load_legal_records(Path(c64_legal_file), dataset="c64")
    saturation_legal_records = _load_legal_records(Path(saturation_legal_file), dataset="saturation_legal")
    saturation_candidate_records = _load_records(Path(saturation_candidates_file), dataset="saturation_candidate")

    known_good_hashes = {record["edge_set_hash"] for record in known_good_records}
    saturation_hashes = {_edge_set_hash(record.get("edge_list", [])) for record in saturation_candidate_records}
    saturation_partition_ids = {_partition_hash(record.get("groups", [])) for record in saturation_candidate_records}
    saturation_matching_ids = {_matching_hash(record.get("inter_edges", [])) for record in saturation_candidate_records}

    details: list[dict[str, Any]] = []
    all_legal_records = [*known_good_records, *c63_records, *c64_records, *saturation_legal_records]
    seen_hashes: Counter[str] = Counter()
    for record in all_legal_records:
        seen_hashes[record["edge_set_hash"]] += 1

    for record in all_legal_records:
        detail = _audit_legal_record(
            record,
            known_good_hashes=known_good_hashes,
            saturation_hashes=saturation_hashes,
            saturation_partition_ids=saturation_partition_ids,
            saturation_matching_ids=saturation_matching_ids,
            duplicate_count=seen_hashes[record["edge_set_hash"]],
        )
        details.append(detail)

    summary = _build_summary(
        known_good_records=known_good_records,
        c63_records=c63_records,
        c64_records=c64_records,
        saturation_legal_records=saturation_legal_records,
        saturation_candidate_records=saturation_candidate_records,
        details=details,
        c63_source=c63_source,
    )
    (output_path / "legal_layer_provenance_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (output_path / "legal_layer_provenance_details.jsonl").open("w", encoding="utf-8") as output:
        for detail in details:
            output.write(json.dumps(detail, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2))
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit legal layer provenance across Stage 6C outputs.")
    parser.add_argument("--known-good-file", type=Path, default=DEFAULT_KNOWN_GOOD)
    parser.add_argument("--c63-legal-file", type=Path, default=None)
    parser.add_argument("--c64-legal-file", type=Path, default=DEFAULT_C64_PATH)
    parser.add_argument("--saturation-candidates-file", type=Path, default=DEFAULT_SATURATION_CANDIDATES)
    parser.add_argument("--saturation-legal-file", type=Path, default=DEFAULT_SATURATION_LEGAL)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "legal_layer_pool" / "audit")
    return parser.parse_args(argv)


def main(args: argparse.Namespace | None = None) -> dict[str, Any]:
    parsed = args or parse_args()
    return run_audit(
        known_good_file=parsed.known_good_file,
        c63_legal_file=parsed.c63_legal_file,
        c64_legal_file=parsed.c64_legal_file,
        saturation_candidates_file=parsed.saturation_candidates_file,
        saturation_legal_file=parsed.saturation_legal_file,
        output_dir=parsed.output_dir,
    )


def _resolve_c63_path(path: str | Path | None) -> Path | None:
    if path is not None:
        return Path(path)
    for candidate in DEFAULT_C63_PATHS:
        if candidate.exists():
            return candidate
    return DEFAULT_C63_PATHS[0]


def _load_legal_records(path: Path, *, dataset: str) -> list[dict[str, Any]]:
    records = []
    for record in _load_records(path, dataset=dataset):
        if _is_legal_record(record):
            records.append(_normalize_record(record, source_file=path, dataset=dataset))
    return records


def _load_records(path: Path, *, dataset: str) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        record = json.loads(line)
        record["_source_file"] = str(path)
        record["_source_line"] = line_no
        record["_dataset"] = dataset
        records.append(record)
    return records


def _normalize_record(record: Mapping[str, Any], *, source_file: Path, dataset: str) -> dict[str, Any]:
    edge_list = [_edge_to_json(edge) for edge in record.get("edge_list", [])]
    groups = [[int(node) for node in group] for group in record.get("groups", [])]
    inter_edges = [_edge_to_json(edge) for edge in record.get("inter_edges", [])]
    radius = int(record.get("radius", 0) or 0)
    mutation_type = record.get("mutation_type") or ("radius_0_baseline" if radius == 0 else "unknown_mutation")
    candidate_source_type = record.get("candidate_source_type") or ("seed" if dataset == "known_good" or radius == 0 else "template_mutation")
    return {
        "source_file": str(source_file),
        "source_line": record.get("_source_line"),
        "dataset": dataset,
        "layer_id": record.get("layer_id"),
        "candidate_id": record.get("candidate_id"),
        "candidate_source_type": candidate_source_type,
        "mutation_type": mutation_type,
        "group_partition_id": record.get("group_partition_id") or _partition_hash(groups),
        "inter_edge_matching_id": record.get("inter_edge_matching_id") or _matching_hash(inter_edges),
        "edge_set_hash": _edge_set_hash(edge_list),
        "edge_list": edge_list,
        "groups": groups,
        "inter_edges": inter_edges,
        "verify_is_legal": bool(record.get("verify_is_legal", record.get("is_legal", False))),
        "cpsat_status": record.get("cpsat_status") or record.get("status"),
        "selected_route_count": record.get("selected_route_count"),
        "feature_summary": record.get("feature_summary", {}),
        "raw": dict(record),
    }


def _audit_legal_record(
    record: Mapping[str, Any],
    *,
    known_good_hashes: set[str],
    saturation_hashes: set[str],
    saturation_partition_ids: set[str],
    saturation_matching_ids: set[str],
    duplicate_count: int,
) -> dict[str, Any]:
    candidate = _candidate_for_checks(record)
    structural_checks = template._fast_structural_check(candidate)
    planarity = check_layer_planarity([_normalize_edge(edge) for edge in record["edge_list"]], nodes=range(len(GRID_COORDS)))
    is_seed = _is_seed(record)
    is_mutated = not is_seed
    is_known_good_duplicate = record["edge_set_hash"] in known_good_hashes
    genuinely_new = is_mutated and not is_known_good_duplicate
    present_in_saturation = record["edge_set_hash"] in saturation_hashes
    missing_reason = None
    if genuinely_new and not present_in_saturation:
        missing_reason = _missing_from_saturation_reason(
            record,
            structural_checks,
            saturation_partition_ids=saturation_partition_ids,
            saturation_matching_ids=saturation_matching_ids,
        )
    valid_legal = (
        bool(record.get("verify_is_legal"))
        and record.get("cpsat_status") in {"OPTIMAL", "FEASIBLE"}
        and structural_checks["valid"]
        and bool(planarity.get("is_planar"))
        and (record.get("selected_route_count") in (None, 30))
    )
    return {
        "source_file": record["source_file"],
        "dataset": record["dataset"],
        "source_line": record.get("source_line"),
        "layer_id": record.get("layer_id"),
        "candidate_id": record.get("candidate_id"),
        "candidate_source_type": record.get("candidate_source_type"),
        "mutation_type": record.get("mutation_type"),
        "group_partition_id": record.get("group_partition_id"),
        "inter_edge_matching_id": record.get("inter_edge_matching_id"),
        "edge_set_hash": record["edge_set_hash"],
        "sorted_edge_list": record["edge_list"],
        "verify_is_legal": record.get("verify_is_legal"),
        "cpsat_status": record.get("cpsat_status"),
        "selected_route_count": record.get("selected_route_count"),
        "feature_summary": record.get("feature_summary", {}),
        "is_seed_or_d4": is_seed,
        "is_mutated": is_mutated,
        "duplicate_edge_set_count": duplicate_count,
        "duplicate_edge_set_legal_layer": duplicate_count > 1,
        "known_good_duplicate": is_known_good_duplicate,
        "genuinely_new_legal_layer": genuinely_new,
        "structure_check": structural_checks,
        "planarity_is_planar": bool(planarity.get("is_planar")),
        "cp_sat_solution_presence": record.get("cpsat_status") in {"OPTIMAL", "FEASIBLE"} and (record.get("selected_route_count") in (None, 30)),
        "strict_verifier_evidence": bool(record.get("verify_is_legal")),
        "valid_legal_layer": valid_legal,
        "present_in_saturation_candidate_trials": present_in_saturation,
        "missing_from_saturation": genuinely_new and not present_in_saturation,
        "missing_from_saturation_reason": missing_reason,
    }


def _candidate_for_checks(record: Mapping[str, Any]) -> dict[str, Any]:
    return template._build_candidate(
        source_transform="audit",
        radius=0 if _is_seed(record) else 1,
        mutation_steps=[str(record.get("mutation_type") or "audit")],
        groups=record.get("groups", []),
        inter_edges=record.get("inter_edges", []),
        require_quotient_k4=False,
    )


def _missing_from_saturation_reason(
    record: Mapping[str, Any],
    structural_checks: Mapping[str, Any],
    *,
    saturation_partition_ids: set[str],
    saturation_matching_ids: set[str],
) -> str:
    partition_hash = _partition_hash(record.get("groups", []))
    matching_hash = _matching_hash(record.get("inter_edges", []))
    if partition_hash not in saturation_partition_ids:
        return "partition_not_enumerated"
    if not structural_checks.get("valid"):
        return "filtered_by_structural_reject"
    if structural_checks.get("quotient_pair_count_profile") != [1, 1, 1, 1, 1, 1]:
        return "matching_not_enumerated_due_to_quotient_not_k4"
    if matching_hash not in saturation_matching_ids:
        return "matching_not_enumerated"
    return "hash_mismatch_or_missing_metadata"


def _build_summary(
    *,
    known_good_records: Sequence[Mapping[str, Any]],
    c63_records: Sequence[Mapping[str, Any]],
    c64_records: Sequence[Mapping[str, Any]],
    saturation_legal_records: Sequence[Mapping[str, Any]],
    saturation_candidate_records: Sequence[Mapping[str, Any]],
    details: Sequence[Mapping[str, Any]],
    c63_source: Path | None,
) -> dict[str, Any]:
    c63_details = [detail for detail in details if detail["dataset"] == "c63"]
    c64_details = [detail for detail in details if detail["dataset"] == "c64"]
    saturation_details = [detail for detail in details if detail["dataset"] == "saturation_legal"]
    invalid = [detail for detail in details if not detail["valid_legal_layer"]]
    c63_new = [detail for detail in c63_details if detail["genuinely_new_legal_layer"]]
    c64_new = [detail for detail in c64_details if detail["genuinely_new_legal_layer"]]
    c63_new_edges = _unique_edges_from_details(c63_new)
    c63_missing = [detail for detail in c63_new if detail["missing_from_saturation"]]
    c63_present = [detail for detail in c63_new if detail["present_in_saturation_candidate_trials"]]
    missing_reasons = Counter(detail["missing_from_saturation_reason"] for detail in [*c63_missing, *[d for d in c64_new if d["missing_from_saturation"]]])
    return {
        "known_good_file_count": len(known_good_records),
        "c63_source_file": str(c63_source) if c63_source else None,
        "known_good_legal_count": len(known_good_records),
        "c63_legal_count": len(c63_records),
        "c63_mutated_legal_count": sum(1 for detail in c63_details if detail["is_mutated"]),
        "c63_unique_legal_edge_count": len(_edge_counts_from_details(c63_details)),
        "c63_genuinely_new_legal_layer_count": len(c63_new),
        "c63_genuinely_new_edge_count": len(c63_new_edges - set(_edge_counts_from_records(known_good_records))),
        "c64_legal_count": len(c64_records),
        "c64_mutated_legal_count": sum(1 for detail in c64_details if detail["is_mutated"]),
        "saturation_legal_count": len(saturation_legal_records),
        "saturation_mutated_legal_count": sum(1 for detail in saturation_details if detail["is_mutated"]),
        "saturation_candidate_count": len(saturation_candidate_records),
        "c63_new_layers_present_in_saturation_count": len(c63_present),
        "c63_new_layers_missing_from_saturation_count": len(c63_missing),
        "duplicate_legal_layer_count": sum(1 for detail in details if detail["duplicate_edge_set_legal_layer"]),
        "invalid_legal_layer_count": len(invalid),
        "missing_from_saturation_reason_histogram": dict(sorted(missing_reasons.items())),
        "main_discrepancy_reason": _main_discrepancy_reason(c63_new, c64_new, saturation_candidate_records),
    }


def _main_discrepancy_reason(
    c63_new: Sequence[Mapping[str, Any]],
    c64_new: Sequence[Mapping[str, Any]],
    saturation_candidate_records: Sequence[Mapping[str, Any]],
) -> str:
    new_layers = [*c63_new, *c64_new]
    if not new_layers:
        return "no_genuinely_new_mutated_legal_layers_found_in_audited_inputs"
    if all(detail.get("structure_check", {}).get("quotient_pair_count_profile") != [1, 1, 1, 1, 1, 1] for detail in new_layers):
        return "mutated_legal_layers_use_known_good_non_k4_quotient_profile_but_saturation_enumerated_only_k4_quotient_matchings"
    if not saturation_candidate_records:
        return "saturation_candidate_trials_missing"
    return "mixed_or_metadata_specific_discrepancy; inspect legal_layer_provenance_details.jsonl"


def _is_legal_record(record: Mapping[str, Any]) -> bool:
    return bool(record.get("verify_is_legal", record.get("is_legal", False)))


def _is_seed(record: Mapping[str, Any]) -> bool:
    return record.get("dataset") == "known_good" or record.get("candidate_source_type") == "seed" or record.get("mutation_type") in {"radius_0_baseline", "seed_known_good"}


def _edge_counts_from_records(records: Sequence[Mapping[str, Any]]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for record in records:
        for edge in record.get("edge_list", []):
            counts[_edge_key(_normalize_edge(edge))] += 1
    return counts


def _edge_counts_from_details(details: Sequence[Mapping[str, Any]]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for detail in details:
        for edge in detail.get("sorted_edge_list", []):
            counts[_edge_key(_normalize_edge(edge))] += 1
    return counts


def _unique_edges_from_details(details: Sequence[Mapping[str, Any]]) -> set[str]:
    return set(_edge_counts_from_details(details))


def _partition_hash(groups: Sequence[Sequence[int]]) -> str:
    return "|".join(",".join(str(node) for node in group) for group in sorted(tuple(sorted(int(node) for node in group)) for group in groups))


def _matching_hash(inter_edges: Sequence[Sequence[int]]) -> str:
    return "|".join(_edge_key(_normalize_edge(edge)) for edge in sorted(_normalize_edge(edge) for edge in inter_edges))


def _edge_set_hash(edge_list: Sequence[Sequence[int]]) -> str:
    return "|".join(_edge_key(_normalize_edge(edge)) for edge in sorted(_normalize_edge(edge) for edge in edge_list))


def _edge_to_json(edge: Sequence[int]) -> list[int]:
    left, right = _normalize_edge(edge)
    return [left, right]


def _normalize_edge(edge: Sequence[int]) -> Edge:
    left, right = int(edge[0]), int(edge[1])
    return (left, right) if left <= right else (right, left)


def _edge_key(edge: Edge) -> str:
    return f"({edge[0]},{edge[1]})"


if __name__ == "__main__":
    main()
