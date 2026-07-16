#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${HOME}/k16"
PYTHON="${PROJECT_ROOT}/.venv/bin/python"
RUNNER="${PROJECT_ROOT}/experiments/run_stage6_gated_overnight.py"

cd "${PROJECT_ROOT}"

if [[ ! -x "${PYTHON}" ]]; then
  echo "Missing virtualenv python: ${PYTHON}" >&2
  exit 1
fi

if [[ ! -f "${RUNNER}" ]]; then
  echo "Missing runner: ${RUNNER}" >&2
  exit 1
fi

if ! command -v tmux >/dev/null 2>&1; then
  echo "Missing tmux; install tmux before starting the smoke." >&2
  exit 1
fi

echo "[degree-smoke] Running template legal layer tests..."
"${PYTHON}" -m pytest -q tests/test_template_legal_layers.py

echo "[degree-smoke] Running known-good calibration tests..."
"${PYTHON}" -m pytest -q tests/test_known_good_calibration.py

STAMP="$(date +%Y%m%d_%H%M%S)"
OUTPUT_DIR="${PROJECT_ROOT}/outputs/overnight/gated_degree_preserving_smoke_${STAMP}"
SESSION_NAME="degree_smoke_${STAMP}"
LOG_PATH="${OUTPUT_DIR}/run.log"
SUMMARY_PATH="${OUTPUT_DIR}/summary.json"
mkdir -p "${OUTPUT_DIR}"

tmux new -d -s "${SESSION_NAME}" \
  "cd '${PROJECT_ROOT}' && '${PYTHON}' experiments/run_stage6_gated_overnight.py \
    --time-budget-hours 0.25 \
    --seed 0 \
    --output-dir '${OUTPUT_DIR}' \
    > '${LOG_PATH}' 2>&1"

echo
echo "[degree-smoke] Detached smoke started."
echo "tmux session: ${SESSION_NAME}"
echo "output dir: ${OUTPUT_DIR}"
echo "log path: ${LOG_PATH}"
echo "summary path: ${SUMMARY_PATH}"
echo
echo "tail -f '${LOG_PATH}'"
echo "watch -n 30 \"cat '${SUMMARY_PATH}' | '${PYTHON}' -m json.tool\""
echo "tmux attach -t '${SESSION_NAME}'"
