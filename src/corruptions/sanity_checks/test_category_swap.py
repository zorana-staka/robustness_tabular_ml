from __future__ import annotations

# Third-party
import numpy as np
import pandas as pd

# Local
from src.corruptions.feature.category_swap import CategorySwapCorruption


# Create test data (categorical + numeric)
np.random.seed(0)

X_test = pd.DataFrame({
    "color": ["red", "green", "blue", "red"] * 2500,
    "size": ["S", "M", "L", "XL"] * 2500,
    "weight": np.random.normal(10, 2.0, 10000),  # numeric
})

severity = 0.10
seed = 42

print("Severity:", severity)
print("Seed:", seed)
print("-" * 60)

# Apply corruption
corr = CategorySwapCorruption(severity=severity, random_state=seed)
X_swapped = corr(X_test)

cat_cols = X_test.select_dtypes(include=["object", "category"]).columns
n_cells = X_test[cat_cols].size

swap_mask = pd.DataFrame(False, index=X_test.index, columns=cat_cols)

for col in cat_cols:
    swap_mask[col] = X_swapped[col] != X_test[col]

observed_ratio = swap_mask.sum().sum() / n_cells
per_col_ratio = swap_mask.mean()

print("Observed swap ratio:", observed_ratio)
print("Expected ratio:     ", severity)
print("-" * 60)

print("Per-column swap ratios:")
print(per_col_ratio)
print("-" * 60)

# Assertions
assert np.isclose(
    observed_ratio,
    severity,
    rtol=0.2,
), "Global swap ratio deviates too much from severity"

assert per_col_ratio.between(
    severity * 0.5,
    severity * 1.5,
).all(), "Per-column swap ratios out of expected range"

# Numeric column untouched
assert np.allclose(
    X_swapped["weight"],
    X_test["weight"],
), "Numeric column modified"

print("✔ CategorySwapCorruption sanity check PASSED")
