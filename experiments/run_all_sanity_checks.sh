#!/usr/bin/env bash
set -euo pipefail

PYTHON="${PYTHON:-python}"

LOG_DIR="runs/sanity_checks"
mkdir -p "$LOG_DIR"

TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_FILE="$LOG_DIR/sanity_checks_${TIMESTAMP}.log"

echo "========================================"
echo "Running ALL corruption sanity checks"
echo "Log file: ${LOG_FILE}"
echo "========================================"

{
  SANITY_TESTS=(
    src.corruptions.sanity.test_missingness
    src.corruptions.sanity.test_value_noise
    src.corruptions.sanity.test_feature_masking
    src.corruptions.sanity.test_outlier_injection
    src.corruptions.sanity.test_category_swap
    src.corruptions.sanity.test_distribution_shift
    src.corruptions.sanity.test_label_flipping
  )

  for TEST in "${SANITY_TESTS[@]}"; do
    echo ""
    echo "----------------------------------------"
    echo "Running sanity check: ${TEST}"
    echo "----------------------------------------"

    $PYTHON -m "$TEST"

    echo "✔ PASSED: ${TEST}"
  done

  echo ""
  echo "========================================"
  echo "ALL SANITY CHECKS PASSED SUCCESSFULLY"
  echo "========================================"

} 2>&1 | tee "$LOG_FILE"
