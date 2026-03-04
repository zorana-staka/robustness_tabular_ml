from __future__ import annotations

# Third-party
import numpy as np
import pandas as pd

# Local
from src.corruptions.feature.missingness import MissingnessCorruption


# Create test data (numeric + categorical)
np.random.seed(0)

X_test = pd.DataFrame({
    "f0": np.random.normal(0, 1.0, 10000),
    "f1": np.random.normal(5, 2.0, 10000),
    "f2": np.random.normal(-3, 0.5, 10000),
    "category": ["A", "B", "C", "A"] * 2500,
})

severity = 0.25
seed = 42

print("Severity:", severity)
print("Seed:", seed)
print("-" * 60)

# Apply corruption
corr = MissingnessCorruption(severity=severity, random_state=seed)
X_miss = corr(X_test)

missing_mask = X_miss.isna()

observed_ratio = missing_mask.sum().sum() / X_test.size

print("Observed missingness ratio:", observed_ratio)
print("Expected ratio:            ", severity)
print("-" * 60)

per_col_ratio = missing_mask.mean()

print("Per-column missingness ratios:")
print(per_col_ratio)
print("-" * 60)

# Assertions
assert np.isclose(
    observed_ratio,
    severity,
    rtol=0.1,
), "Global missingness ratio deviates too much from severity"

assert per_col_ratio.between(
    severity * 0.5,
    severity * 1.5,
).all(), "Per-column missingness ratios out of expected range"

print("✔ MissingnessCorruption sanity check PASSED")
