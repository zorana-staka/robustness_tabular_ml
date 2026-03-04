#!/usr/bin/env bash
set -euo pipefail

PYTHON="${PYTHON:-python}"
MODULE="src.models.train_baseline"

eval "$(./experiments/load_settings.sh)"

mkdir -p "${LOG_DIR}"

TIMESTAMP="$(date +"%Y-%m-%d_%H-%M-%S")"
LOG_FILE="${LOG_DIR}/baseline_training_${TIMESTAMP}.log"

START_TS="$(date +%s)"

{
  echo "============================================================"
  echo "BASELINE TRAINING — ORCHESTRATION LOG"
  echo "============================================================"
  echo "Start time:        $(date)"
  echo "Python executable: ${PYTHON}"
  echo "Module:            ${MODULE}"
  echo "Random state:      ${RANDOM_STATE}"
  echo "Working directory: $(pwd)"
  echo
  echo "Configs:"
  for c in "${CONFIGS[@]}"; do echo "  - $c"; done
  echo
  echo "Models:"
  for m in "${MODELS[@]}"; do echo "  - $m"; done
  echo "============================================================"
  echo
} >> "${LOG_FILE}"

STATUS="SUCCESS"

for CONFIG in "${CONFIGS[@]}"; do
  DATASET="$(basename "$CONFIG" .yaml)"

  for MODEL in "${MODELS[@]}"; do
    {
      echo "--------------------------------------------"
      echo "Running:"
      echo "  Dataset: ${DATASET}"
      echo "  Model:   ${MODEL}"
      echo "  Config:  ${CONFIG}"
      echo "  Started: $(date)"
      echo "--------------------------------------------"
    } >> "${LOG_FILE}"

    if ! $PYTHON -m $MODULE \
        --config "$CONFIG" \
        --split-dir "$SPLIT_DIR" \
        --models-dir "$MODELS_DIR" \
        --table-dir-results "$RESULTS_TABLES" \
        --table-results "$TRAINING_RESULTS" \
        --model "$MODEL" \
        --random-state "$RANDOM_STATE" \
        >> "${LOG_FILE}" 2>&1
    then
      STATUS="FAILED"
      {
        echo "FAILED:"
        echo "  Dataset: ${DATASET}"
        echo "  Model:   ${MODEL}"
        echo "  Time:    $(date)"
        echo
      } >> "${LOG_FILE}"
      break 2
    fi

    {
      echo "✔ Finished successfully at $(date)"
      echo
    } >> "${LOG_FILE}"

  done
done

END_TS="$(date +%s)"
ELAPSED=$((END_TS - START_TS))

{
  echo "============================================================"
  echo "RUN SUMMARY"
  echo "============================================================"
  echo "End time:     $(date)"
  echo "Status:       ${STATUS}"
  echo "Elapsed time: ${ELAPSED} seconds"
  printf "Elapsed time: %02d:%02d:%02d (hh:mm:ss)\n" \
    $((ELAPSED/3600)) $(((ELAPSED%3600)/60)) $((ELAPSED%60))
  echo "============================================================"
} >> "${LOG_FILE}"
