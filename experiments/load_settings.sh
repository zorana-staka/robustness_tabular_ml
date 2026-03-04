#!/usr/bin/env bash
set -euo pipefail

SETTINGS_FILE="${SETTINGS_FILE:-configs/settings.yaml}"

python - <<'EOF'
from pathlib import Path
import yaml

settings_path = Path("configs/settings.yaml")

if not settings_path.exists():
    raise FileNotFoundError(f"Settings file not found: {settings_path}")

with open(settings_path, "r") as f:
    s = yaml.safe_load(f)

# -----------------------------
# Experiment-level settings
# -----------------------------
datasets = s["experiment"]["datasets"]
models = s["experiment"]["models"]
test_size = s["experiment"]["split"]["test_size"]
random_state = s["experiment"]["random_state"]

# -----------------------------
# Paths
# -----------------------------
paths = s["paths"]

# -----------------------------
# Tables
# -----------------------------
tables = s["files"]

# -----------------------------
# Emit Bash variables
# -----------------------------
def bash_array(name, values):
    print(f'{name}=(')
    for v in values:
        print(f'  "{v}"')
    print(')')

bash_array("CONFIGS", datasets)
bash_array("MODELS", models)

print(f'TEST_SIZE="{test_size}"')
print(f'RANDOM_STATE="{random_state}"')

# Logs
print(f'LOG_DIR="{paths["logs"]["root"]}"')

# Results
print(f'RESULTS_TABLES="{paths["results"]["tables"]}"')
print(f'MODELS_DIR="{paths["results"]["models"]}"')
print(f'SPLIT_DIR="{paths["results"]["splits"]}"')
print(f'CORRUPTED_DIR="{paths["results"]["corrupted"]}"')
print(f'PLOTS_PAPER="{paths["results"]["plots_paper"]}"')
print(f'PLOTS_SUPPLEMENTARY="{paths["results"]["plots_supplementary"]}"')

# Tables
print(f'TRAINING_RESULTS="{tables["tables"]["training_results"]}"')
print(f'CORRUPTION_RESULTS="{tables["tables"]["corruption_results"]}"')
print(f'SEED_AGG_CURVES="{tables["tables"]["seed_agg_curves"]}"')
print(f'ROBUSTNESS_METRICS="{tables["tables"]["robustness_metrics"]}"')
print(f'ROBUSTNESS_PER_SEED="{tables["tables"]["robustness_per_seed"]}"')
print(f'STATISTICAL_TESTS="{tables["tables"]["statistical_tests"]}"')


EOF
