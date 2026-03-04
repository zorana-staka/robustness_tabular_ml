#!/usr/bin/env bash
set -euo pipefail

PYTHON="${PYTHON:-python}"
MODULE="src.evaluation.evaluate_all_corruptions"

eval "$(./experiments/load_settings.sh)"

mkdir -p "${LOG_DIR}"

TIMESTAMP="$(date +"%Y-%m-%d_%H-%M-%S")"
LOG_FILE="${LOG_DIR}/evaluation_${TIMESTAMP}.log"

GLOBAL_START=$(date +%s)

{
  echo "============================================================"
  echo "PARALLEL CORRUPTION EVALUATION — FULL RUN"
  echo "Started at: $(date)"
  echo "Python: $(which ${PYTHON})"
  echo "Module: ${MODULE}"
  echo
  echo "Datasets:"
  for c in "${CONFIGS[@]}"; do
    echo "  - ${c}"
  done
  echo
  echo "Models:"
  for m in "${MODELS[@]}"; do
    echo "  - ${m}"
  done
  echo "============================================================"
  echo

  for CONFIG in "${CONFIGS[@]}"; do
    DATASET="$(basename "$CONFIG" .yaml)"

    for MODEL in "${MODELS[@]}"; do
      echo "------------------------------------------------------------"
      echo "Dataset: ${DATASET}"
      echo "Model:   ${MODEL}"
      echo "Config:  ${CONFIG}"
      echo "Command:"
      echo "  ${PYTHON} -m ${MODULE} --config ${CONFIG} --model ${MODEL}"
      echo "Started at: $(date)"
      echo "------------------------------------------------------------"

      START_TIME=$(date +%s)

      ${PYTHON} -m ${MODULE} \
        --config "${CONFIG}" \
        --split-dir "$SPLIT_DIR" \
        --models-dir "$MODELS_DIR" \
        --table-dir-results "$RESULTS_TABLES" \
        --eval-results "$CORRUPTION_RESULTS" \
        --model "${MODEL}"

      END_TIME=$(date +%s)
      ELAPSED=$((END_TIME - START_TIME))

      echo
      echo "Finished at: $(date)"
      echo "Elapsed time: ${ELAPSED} seconds"
      echo "Status: SUCCESS"
      echo "------------------------------------------------------------"
      echo
    done
  done

  GLOBAL_END=$(date +%s)
  TOTAL_ELAPSED=$((GLOBAL_END - GLOBAL_START))

  echo "============================================================"
  echo "EVALUATION RUN COMPLETED SUCCESSFULLY"
  echo "Finished at: $(date)"
  echo "Total elapsed time: ${TOTAL_ELAPSED} seconds"
  echo "Log file: ${LOG_FILE}"
  echo "============================================================"

} > "${LOG_FILE}" 2>&1
