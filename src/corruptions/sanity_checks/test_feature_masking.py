from __future__ import annotations

# Third-party
import numpy as np
import pandas as pd

# Local
from src.corruptions.feature.feature_masking import FeatureMaskingCorruption


# Create test data (mixed numeric + categorical)
np.random.seed(0)

X_test = pd.DataFrame({
    "f0": np.random.normal(0, 1.0, 10000),
    "f1": np.random.normal(5, 2.0, 10000),
    "f2": np.random.normal(-3, 0.5, 10000),
    "category": ["A", "B", "C", "A"] * 2500,
})

severity = 0.20
seed = 42

print("Severity:", severity)
print("Seed:", seed)
print("-" * 60)

# Apply corruption
corr = FeatureMaskingCorruption(severity=severity, random_state=seed)
X_masked = corr(X_test)

num_masked = (
    X_masked.isna().sum().sum()
    + (X_masked == "__MASK__").sum().sum()
)

total_cells = X_test.shape[0] * X_test.shape[1]
observed_ratio = num_masked / total_cells

print("Observed masked ratio:", observed_ratio)
print("Expected ratio:       ", severity)

print("-" * 60)

mask_ratios = {}

for col in X_test.columns:
    if pd.api.types.is_numeric_dtype(X_test[col]):
        mask_ratios[col] = X_masked[col].isna().mean()
    else:
        mask_ratios[col] = (X_masked[col] == "__MASK__").mean()

mask_ratios = pd.Series(mask_ratios)

print("Per-column masking ratios:")
print(mask_ratios)

print("-" * 60)

# Assertions (robust & correct)
assert np.isclose(
    observed_ratio,
    severity,
    rtol=0.1,
), "Global masking ratio deviates too much from severity"

assert mask_ratios.between(
    severity * 0.5,
    severity * 1.5,
).all(), "Per-column masking ratios out of expected range"

print("✔ FeatureMaskingCorruption sanity check PASSED")
