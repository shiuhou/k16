#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${HOME}/k16"
PYTHON="${PROJECT_ROOT}/.venv/bin/python"
RUNNER="${PROJECT_ROOT}/experiments/run_stage6_gated_overnight.py"
SMOKE_DIR="${PROJECT_ROOT}/outputs/overnight/gated_smoke"

cd "${PROJECT_ROOT}"

if [[ ! -f "${RUNNER}" ]]; then
  echo "Missing runner: ${RUNNER}" >&2
  exit 1
fi

if [[ ! -x "${PYTHON}" ]]; then
  echo "Missing virtualenv python: ${PYTHON}" >&2
  exit 1
fi

if ! command -v tmux >/dev/null 2>&1; then
  echo "Missing tmux; install tmux before starting the overnight job." >&2
  exit 1
fi

echo "[stage6] Running known-good calibration tests..."
"${PYTHON}" -m pytest -q tests/test_known_good_calibration.py

echo "[stage6] Running template legal layer tests..."
"${PYTHON}" -m pytest -q tests/test_template_legal_layers.py

echo "[stage6] Running 10-minute gated smoke..."
"${PYTHON}" experiments/run_stage6_gated_overnight.py \
  --time-budget-hours 0.17 \
  --seed 0 \
  --output-dir outputs/overnight/gated_smoke

SMOKE_SUMMARY="${SMOKE_DIR}/summary.json"
if [[ ! -f "${SMOKE_SUMMARY}" ]]; then
  echo "Smoke failed: summary not found at ${SMOKE_SUMMARY}" >&2
  exit 1
fi

SMOKE_STATUS="$("${PYTHON}" - <<'PY'
import json
from pathlib import Path
summary = json.loads(Path("outputs/overnight/gated_smoke/summary.json").read_text())
print(summary.get("pipeline_status", "UNKNOWN"))
PY
)"

if [[ "${SMOKE_STATUS}" == "pipeline_failed" ]]; then
  echo "Smoke failed: pipeline_status=${SMOKE_STATUS}" >&2
  exit 1
fi

STAMP="$(date +%Y%m%d_%H%M%S)"
OUTPUT_DIR="${PROJECT_ROOT}/outputs/overnight/gated_seed0_10h_${STAMP}"
SESSION_NAME="stage6_overnight_${STAMP}"
LOG_PATH="${OUTPUT_DIR}/run.log"
SUMMARY_PATH="${OUTPUT_DIR}/summary.json"
mkdir -p "${OUTPUT_DIR}"

tmux new -d -s "${SESSION_NAME}" \
  "cd '${PROJECT_ROOT}' && '${PYTHON}' experiments/run_stage6_gated_overnight.py \
    --time-budget-hours 10 \
    --seed 0 \
    --resume \
    --output-dir '${OUTPUT_DIR}' \
    > '${LOG_PATH}' 2>&1"

echo
echo "[stage6] Overnight job started."
echo "tmux session: ${SESSION_NAME}"
echo "log path: ${LOG_PATH}"
echo "summary path: ${SUMMARY_PATH}"
echo
echo "tmux ls"
tmux ls
echo
echo "tail -f '${LOG_PATH}'"
echo "watch -n 60 \"cat '${SUMMARY_PATH}' | '${PYTHON}' -m json.tool\""
echo "tmux attach -t '${SESSION_NAME}'"
