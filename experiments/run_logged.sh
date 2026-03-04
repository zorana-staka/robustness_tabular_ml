#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

LOG_DIR="${PROJECT_ROOT}/runs/commands"
mkdir -p "${LOG_DIR}"

TIMESTAMP="$(date +"%Y-%m-%d_%H-%M-%S")"
CMD_LOG="${LOG_DIR}/commands_${TIMESTAMP}.log"

START_TIME_EPOCH=$(date +%s)

# Record command metadata
{
  echo "============================================================"
  echo "Command run at (local): $(date)"
  echo "Command run at (UTC):   $(date -u)"
  echo "Working directory: $(pwd)"
  echo "Project root: ${PROJECT_ROOT}"
  echo "------------------------------------------------------------"
  echo "Command:"
  printf '  %q ' "$@"
  echo
  echo "------------------------------------------------------------"
} | tee -a "${CMD_LOG}"

"$@" 2>&1 | tee -a "${CMD_LOG}"

EXIT_CODE=${PIPESTATUS[0]}

END_TIME_EPOCH=$(date +%s)
ELAPSED=$((END_TIME_EPOCH - START_TIME_EPOCH))

printf -v ELAPSED_FMT '%02d:%02d:%02d' \
  $((ELAPSED/3600)) $((ELAPSED%3600/60)) $((ELAPSED%60))

{
  echo "------------------------------------------------------------"
  echo "Exit code: ${EXIT_CODE}"
  echo "Finished at (local): $(date)"
  echo "Finished at (UTC):   $(date -u)"
  echo "Elapsed time: ${ELAPSED_FMT}"
  echo "============================================================"
} | tee -a "${CMD_LOG}"

exit "${EXIT_CODE}"
