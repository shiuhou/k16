#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

mode="${1:---dry-run}"
if [[ "${mode}" != "--dry-run" && "${mode}" != "--apply" ]]; then
  echo "Usage: $0 [--dry-run|--apply]" >&2
  exit 2
fi

should_keep_output() {
  local path="$1"

  case "${path}" in
    outputs/*.json | \
    outputs/*/summary.json | \
    outputs/*/*_summary.json | \
    outputs/*/run_metadata.json | \
    outputs/*/legal_layers.jsonl | \
    outputs/*/legal_layers/*.json | \
    outputs/legal_layer_pool/calibration/known_good_layers.jsonl | \
    outputs/legal_layer_pool/body_skeleton_calibration/actual_skeletons.jsonl | \
    outputs/legal_layer_pool/body_skeleton_calibration/generated_palette_recall.jsonl | \
    outputs/legal_layer_pool/body_skeleton_templates/actual_derived_templates*.jsonl | \
    outputs/legal_layer_pool/body_skeleton_scan_actual_derived_full/macro_feasible_candidates.jsonl | \
    outputs/legal_layer_pool/structural_coverage/planar_structural_candidates.jsonl | \
    outputs/legal_layer_pool/structural_routing/routing_trials.jsonl | \
    outputs/legal_layer_pool/structural_routing/failed_layers.jsonl | \
    outputs/legal_layer_pool/saturation/candidate_trials.jsonl | \
    outputs/legal_layer_pool/saturation/legal_layers.jsonl | \
    outputs/legal_layer_pool/profile_saturation/legal_layers.jsonl | \
    outputs/legal_layer_pool/joint_calibration_v2/*.jsonl | \
    outputs/legal_layer_pool/joint_structural_bounded_v2/*.jsonl | \
    outputs/legal_layer_pool/joint_skeleton_connector_calibration/*.jsonl | \
    outputs/legal_layer_pool/joint_conflict_core/* | \
    outputs/overnight/gated_c64_smoke/legal_layers.jsonl | \
    outputs/overnight/gated_degree_preserving_smoke_20260706_140119/gate3_long_pool/legal_layers.jsonl)
      return 0
      ;;
  esac

  return 1
}

removed_files=0
removed_bytes=0

remove_file() {
  local path="$1"
  local size
  size="$(stat -c '%s' "${path}")"
  removed_files=$((removed_files + 1))
  removed_bytes=$((removed_bytes + size))

  if [[ "${mode}" == "--apply" ]]; then
    rm -f -- "${path}"
  else
    printf 'would remove %s\n' "${path}"
  fi
}

while IFS= read -r -d '' cache_dir; do
  if [[ "${mode}" == "--apply" ]]; then
    rm -rf -- "${cache_dir}"
  else
    printf 'would remove %s/\n' "${cache_dir}"
  fi
done < <(find k16_router experiments tests -type d -name __pycache__ -print0)

if [[ -d .pytest_cache ]]; then
  if [[ "${mode}" == "--apply" ]]; then
    rm -rf -- .pytest_cache
  else
    printf 'would remove .pytest_cache/\n'
  fi
fi

if [[ -d outputs ]]; then
  while IFS= read -r -d '' path; do
    if ! should_keep_output "${path}"; then
      remove_file "${path}"
    fi
  done < <(find outputs -type f -print0)

  if [[ "${mode}" == "--apply" ]]; then
    find outputs -depth -type d -empty -delete
  fi
fi

printf '%s files, %s bytes selected for cleanup (%s).\n' \
  "${removed_files}" "${removed_bytes}" "${mode}"
