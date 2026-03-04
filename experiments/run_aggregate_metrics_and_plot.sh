#!/usr/bin/env bash
set -euo pipefail

PYTHON="${PYTHON:-python}"

eval "$(./experiments/load_settings.sh)"

echo "========================================"
echo "Aggregation + Metrics + Plots"
echo "========================================"

# -----------------------------
# Seed aggregation
# -----------------------------
$PYTHON -m src.aggregation.aggregate_seeds \
  --configs "${CONFIGS}" \
  --table-dir-results "$RESULTS_TABLES" \
  --eval-results "$CORRUPTION_RESULTS" \
  --out "${SEED_AGG_CURVES}"

# -----------------------------
# Robustness metrics per seed
# -----------------------------
$PYTHON -m src.analysis.compute_robustness_metrics_per_seed \
  --table-dir-results "$RESULTS_TABLES" \
  --eval-results "$CORRUPTION_RESULTS" \
  --training "$TRAINING_RESULTS" \
  --out "$ROBUSTNESS_PER_SEED"

# -----------------------------
# Statistical tests (Wilcoxon + BH-FDR)
# -----------------------------
$PYTHON -m src.analysis.compute_statistical_tests \
  --table-dir-results "$RESULTS_TABLES" \
  --metrics-per-seed "${ROBUSTNESS_PER_SEED}" \
  --out "${STATISTICAL_TESTS}" \
  --alpha 0.05 \
  --alternative two-sided

# -----------------------------
# Aggregate robustness metrics (Step 4)
# -----------------------------
$PYTHON -m src.aggregation.aggregate_robustness_metrics \
  --table-dir-results "$RESULTS_TABLES" \
  --metrics-per-seed "$ROBUSTNESS_PER_SEED" \
  --out "$ROBUSTNESS_METRICS"


# -----------------------------
# Paper Figure 1
# -----------------------------
$PYTHON -m src.plotting.plot_fig1_income_robustness \
  --curves "${SEED_AGG_CURVES}" \
  --table-dir-results "$RESULTS_TABLES" \
  --outdir "${PLOTS_PAPER}" \
  --metric roc_auc


# -----------------------------
# Paper Figure 2
# -----------------------------
$PYTHON -m src.plotting.plot_fig2_heloc_missingness \
  --curves "${SEED_AGG_CURVES}" \
  --table-dir-results "$RESULTS_TABLES" \
  --outdir "${PLOTS_PAPER}" \
  --metric accuracy


# -----------------------------
# Paper Figure 3
# -----------------------------
$PYTHON -m src.plotting.plot_fig3_aucorr_heatmap \
  --metrics "${ROBUSTNESS_METRICS}" \
  --table-dir-results "$RESULTS_TABLES" \
  --metric accuracy \
  --value-col rel_auc_mean \
  --outdir "${PLOTS_PAPER}"

# # -----------------------------
# # Supplementary figures
# # -----------------------------
# $PYTHON -m src.plotting.plot_supplementary \
#   --curves "${SEED_AGG_CURVES}" \
#   --table-dir-results "$RESULTS_TABLES" \
#   --robustness "${ROBUSTNESS_METRICS}" \
#   --outdir "${PLOTS_SUPPLEMENTARY}"


echo "========================================"
echo "Aggregation + Metrics + Plots completed successfully"
echo "========================================"
