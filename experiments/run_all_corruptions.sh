#!/usr/bin/env bash
set -euo pipefail

PYTHON="${PYTHON:-python}"
MODULE="src.corruptions.apply_corruptions"

eval "$(./experiments/load_settings.sh)"

mkdir -p "${LOG_DIR}"

TIMESTAMP="$(date +"%Y-%m-%d_%H-%M-%S")"
LOG_FILE="${LOG_DIR}/corruptions_${TIMESTAMP}.log"

START_TS="$(date +%s)"

exec > "${LOG_FILE}" 2>&1

echo "============================================================"
echo "CORRUPTION GENERATION — REGISTRY DRIVEN"
echo "Started at: $(date)"
echo "Host: $(hostname)"
echo "Working dir: $(pwd)"
echo "Python: $($PYTHON --version)"
echo "============================================================"
echo

echo ">>> Reading corruption registry"
REGISTRY_OUTPUT="$($PYTHON -m src.corruptions.print_registry)"

echo
echo "--- Registry snapshot ---"
echo "${REGISTRY_OUTPUT}"
echo "-------------------------"
echo

declare -A FEATURE_SEVERITIES
declare -A LABEL_SEVERITIES
FEATURE_CORRUPTIONS=()
LABEL_CORRUPTIONS=()
SEEDS=()

while IFS='|' read -r KEY VALUE; do
  case "$KEY" in
    FEATURE)
      NAME="${VALUE%%:*}"
      LEVELS="${VALUE##*:}"
      FEATURE_CORRUPTIONS+=("$NAME")
      FEATURE_SEVERITIES["$NAME"]="$LEVELS"
      ;;
    LABEL)
      NAME="${VALUE%%:*}"
      LEVELS="${VALUE##*:}"
      LABEL_CORRUPTIONS+=("$NAME")
      LABEL_SEVERITIES["$NAME"]="$LEVELS"
      ;;
    SEEDS)
      IFS=',' read -ra SEEDS <<< "$VALUE"
      ;;
  esac
done <<< "$REGISTRY_OUTPUT"

echo "Parsed feature corruptions: ${FEATURE_CORRUPTIONS[*]}"
echo "Parsed label corruptions:   ${LABEL_CORRUPTIONS[*]}"
echo "Seeds:                      ${SEEDS[*]}"
echo

echo "============================================================"
echo "APPLYING FEATURE CORRUPTIONS"
echo "============================================================"
echo

for CONFIG in "${CONFIGS[@]}"; do
  DATASET="$(basename "$CONFIG" .yaml)"
  for CORR in "${FEATURE_CORRUPTIONS[@]}"; do
    IFS=',' read -ra LEVELS <<< "${FEATURE_SEVERITIES[$CORR]}"

    for SEV in "${LEVELS[@]}"; do
      for SEED in "${SEEDS[@]}"; do

        echo "------------------------------------------------------------"
        echo "Dataset:   ${DATASET}"
        echo "Config:    ${CONFIG}"
        echo "Type:      FEATURE"
        echo "Corruption:${CORR}"
        echo "Severity:  ${SEV}"
        echo "Seed:      ${SEED}"
        echo "Started:   $(date)"
        echo "------------------------------------------------------------"

        $PYTHON -m $MODULE \
          --config "$CONFIG" \
          --split-dir "$SPLIT_DIR" \
          --corrupted-dir "$CORRUPTED_DIR" \
          --corruption "$CORR" \
          --severity "$SEV" \
          --random-state "$SEED"

        echo "Finished:  $(date)"
        echo "STATUS:    SUCCESS"
        echo
      done
    done
  done
done

echo "============================================================"
echo "APPLYING LABEL CORRUPTIONS"
echo "============================================================"
echo

for CONFIG in "${CONFIGS[@]}"; do
  DATASET="$(basename "$CONFIG" .yaml)"
  for CORR in "${LABEL_CORRUPTIONS[@]}"; do
    IFS=',' read -ra LEVELS <<< "${LABEL_SEVERITIES[$CORR]}"

    for SEV in "${LEVELS[@]}"; do
      for SEED in "${SEEDS[@]}"; do

        echo "------------------------------------------------------------"
        echo "Dataset:   ${DATASET}"
        echo "Config:    ${CONFIG}"
        echo "Type:      LABEL"
        echo "Corruption:${CORR}"
        echo "Severity:  ${SEV}"
        echo "Seed:      ${SEED}"
        echo "Started:   $(date)"
        echo "------------------------------------------------------------"

        $PYTHON -m $MODULE \
          --config "$CONFIG" \
          --split-dir "$SPLIT_DIR" \
          --corrupted-dir "$CORRUPTED_DIR" \
          --corruption "$CORR" \
          --severity "$SEV" \
          --random-state "$SEED"

        echo "Finished:  $(date)"
        echo "STATUS:    SUCCESS"
        echo
      done
    done
  done
done

END_TS="$(date +%s)"
ELAPSED="$((END_TS - START_TS))"

H=$((ELAPSED / 3600))
M=$(((ELAPSED % 3600) / 60))
S=$((ELAPSED % 60))

echo "============================================================"
echo "ALL CORRUPTIONS COMPLETED SUCCESSFULLY"
echo "Finished at: $(date)"
echo "Total elapsed time: ${H}h ${M}m ${S}s"
echo "Log file: ${LOG_FILE}"
echo "============================================================"
