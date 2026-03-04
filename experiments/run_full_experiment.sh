#!/usr/bin/env bash
set -euo pipefail

echo "============================================================"
echo "FULL ROBUSTNESS EXPERIMENT PIPELINE"
echo "============================================================"
echo "Started at: $(date)"
echo "Working directory: $(pwd)"
echo "============================================================"

# ------------------------------------------------------------
# STEP 1 — Train / test splits
# ------------------------------------------------------------
echo ""
echo "[STEP 1] Creating train/test splits"
echo "------------------------------------------------------------"

./experiments/run_logged.sh \
  ./experiments/run_all_splits.sh

# ------------------------------------------------------------
# STEP 2 — Train clean baselines
# ------------------------------------------------------------
echo ""
echo "[STEP 2] Training baseline models"
echo "------------------------------------------------------------"

./experiments/run_logged.sh \
  ./experiments/run_all_training_baseline.sh

# ------------------------------------------------------------
# STEP 3 — Apply all corruptions
# ------------------------------------------------------------
echo ""
echo "[STEP 3] Applying all corruptions (feature + label)"
echo "------------------------------------------------------------"

./experiments/run_logged.sh \
  ./experiments/run_all_corruptions.sh

# ------------------------------------------------------------
# STEP 4 — Evaluate all corruptions
# ------------------------------------------------------------
echo ""
echo "[STEP 4] Evaluating all corrupted datasets"
echo "------------------------------------------------------------"

./experiments/run_logged.sh \
  ./experiments/run_all_evaluations.sh

# ------------------------------------------------------------
# STEP 5 — Aggregate seeds + robustness metrics + plots
# ------------------------------------------------------------
echo ""
echo "[STEP 5] Aggregation + robustness metrics + plots"
echo "------------------------------------------------------------"

./experiments/run_logged.sh \
  ./experiments/run_aggregate_metrics_and_plot.sh

# ------------------------------------------------------------
# DONE
# ------------------------------------------------------------
echo ""
echo "============================================================"
echo "FULL PIPELINE COMPLETED SUCCESSFULLY"
echo "Finished at: $(date)"
echo ""
echo "Final artifacts:"
echo "  - results/tables/training_results.csv"
echo "  - results/tables/corruption_results.csv"
echo "  - results/tables/seed_agg_curves.csv"
echo "  - results/tables/robustness_metrics.csv"
echo "  - results/plots/"
echo "  - runs/logs/"
echo "============================================================"
