#!/usr/bin/env bash
set -euo pipefail

# ----------------------------------------
# CLEANUP SCRIPT FOR GENERATED ARTIFACTS
#
# Default: deletes EVERYTHING generated
#
# Optional flags:
#   --splits        delete split artifacts
#   --training      delete training artifacts
#   --corruptions   delete corruption artifacts
#   --evaluation    delete evaluation artifacts
#   --logs          delete command + run logs
#
# Examples:
#   ./cleanup_generated.sh
#   ./cleanup_generated.sh --training
#   ./cleanup_generated.sh --corruptions --evaluation
# ----------------------------------------

# Safety check: must run from project root
if [[ ! -d "src" || ! -d "configs" ]]; then
  echo "ERROR: Must be run from project root."
  exit 1
fi

# If no args → delete everything
DELETE_ALL=true
DELETE_SPLITS=false
DELETE_TRAINING=false
DELETE_CORRUPTIONS=false
DELETE_EVALUATION=false
DELETE_PLOTTING=false
DELETE_LOGS=false

if [[ $# -gt 0 ]]; then
  DELETE_ALL=false
  for arg in "$@"; do
    case "$arg" in
      --splits)        DELETE_SPLITS=true ;;
      --training)      DELETE_TRAINING=true ;;
      --corruptions)   DELETE_CORRUPTIONS=true ;;
      --evaluation)    DELETE_EVALUATION=true ;;
      --plotting)      DELETE_PLOTTING=true ;;
      --logs)          DELETE_LOGS=true ;;
      *)
        echo "Unknown option: $arg"
        exit 1
        ;;
    esac
  done
fi

echo "========================================"
echo "CLEANUP STARTED"
echo "========================================"

# ----------------------------------------
# SPLITS
# ----------------------------------------
if [[ "$DELETE_ALL" == true || "$DELETE_SPLITS" == true ]]; then
  echo "Deleting split artifacts..."
  rm -rf results/splits
  rm -rf runs/logs/splits*
fi

# ----------------------------------------
# TRAINING
# ----------------------------------------
if [[ "$DELETE_ALL" == true || "$DELETE_TRAINING" == true ]]; then
  echo "Deleting training artifacts..."
  rm -rf results/models
  rm -f  results/tables/training_results.csv
  rm -rf runs/logs/training*
fi

# ----------------------------------------
# CORRUPTIONS
# ----------------------------------------
if [[ "$DELETE_ALL" == true || "$DELETE_CORRUPTIONS" == true ]]; then
  echo "Deleting corruption artifacts..."
  rm -rf results/corrupted
  rm -rf runs/logs/corruption*
fi

# ----------------------------------------
# EVALUATION
# ----------------------------------------
if [[ "$DELETE_ALL" == true || "$DELETE_EVALUATION" == true ]]; then
  echo "Deleting evaluation artifacts..."
  rm -f  results/tables/corruption_evaluation_results.csv
  rm -rf runs/logs/evaluation*
fi

# ----------------------------------------
# PLOTTING (AND AGGREGATION)
# ----------------------------------------
if [[ "$DELETE_ALL" == true || "$DELETE_PLOTTING" == true ]]; then
  echo "Deleting command & nohup logs..."
  rm -f  results/tables/robustness_metrics.csv
  rm -f  results/tables/seed_agg_curves.csv
  rm -rf results/plots
fi

# ----------------------------------------
# COMMAND / NOHUP LOGS
# ----------------------------------------
if [[ "$DELETE_ALL" == true || "$DELETE_LOGS" == true ]]; then
  echo "Deleting command & nohup logs..."
  rm -rf runs/commands
  rm -rf runs/logs
fi

# ----------------------------------------
# RECREATE EMPTY STRUCTURE
# ----------------------------------------
echo "Recreating directory structure..."
mkdir -p results/splits
mkdir -p results/models
mkdir -p results/tables
mkdir -p results/corrupted
mkdir -p runs/commands

echo "========================================"
echo "CLEANUP COMPLETE"
echo "========================================"
