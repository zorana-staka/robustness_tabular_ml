from __future__ import annotations

# Third-party
import numpy as np
import pandas as pd

# Local
from src.corruptions.feature.outlier_injection import OutlierInjectionCorruption


# Create test data
np.random.seed(0)

X_test = pd.DataFrame({
    "f0": np.random.normal(0, 1.0, 10000),
    "f1": np.random.normal(5, 2.0, 10000),
    "f2": np.random.normal(-3, 0.5, 10000),
    "category": ["A", "B", "C", "A"] * 2500,
})

severity = 0.05
seed = 42
K = 6.0  # must match corruption

print("Severity:", severity)
print("Seed:", seed)
print("-" * 60)

# Apply corruption
corr = OutlierInjectionCorruption(severity=severity, random_state=seed)
X_out = corr(X_test)

num_cols = X_test.select_dtypes(include="number").columns
n_cells = X_test[num_cols].size

outlier_mask = pd.DataFrame(False, index=X_test.index, columns=num_cols)

for col in num_cols:
    mu = X_test[col].mean()
    sigma = X_test[col].std()

    outlier_mask[col] = (X_out[col] - mu).abs() > (K * sigma)

observed_ratio = outlier_mask.sum().sum() / n_cells
per_col_ratio = outlier_mask.mean()

print("Observed outlier ratio:", observed_ratio)
print("Expected ratio:       ", severity)
print("-" * 60)

print("Per-column outlier ratios:")
print(per_col_ratio)
print("-" * 60)

# Assertions
assert np.isclose(
    observed_ratio,
    severity,
    rtol=0.2,
), "Global outlier ratio deviates too much from severity"

assert per_col_ratio.between(
    severity * 0.5,
    severity * 1.5,
).all(), "Per-column outlier ratios out of expected range"

assert (X_out["category"] == X_test["category"]).all(), \
    "Categorical column modified"

print("✔ OutlierInjectionCorruption sanity check PASSED")
