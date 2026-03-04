from __future__ import annotations

# Third-party
import numpy as np
import pandas as pd

# Local
from src.corruptions.feature.distribution_shift import DistributionShiftCorruption


# Create test data (numeric + categorical)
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
corr = DistributionShiftCorruption(severity=severity, random_state=seed)
X_shifted = corr(X_test)

num_cols = X_test.select_dtypes(include="number").columns

orig_means = X_test[num_cols].mean()
shifted_means = X_shifted[num_cols].mean()

orig_stds = X_test[num_cols].std()
shifted_stds = X_shifted[num_cols].std()

mean_shift = (shifted_means - orig_means).abs()
std_ratio = shifted_stds / orig_stds

print("Mean shifts (absolute):")
print(mean_shift)
print("-" * 60)

print("Std ratios:")
print(std_ratio)
print("-" * 60)

# Assertions (robust, not exact)
# Mean shift should be proportional to severity
assert (mean_shift > 0).all(), "No mean shift detected"

# Std should scale roughly by (1 + severity)
assert np.allclose(
    std_ratio.mean(),
    1.0 + severity,
    rtol=0.15,
), "Std scaling deviates from expected range"

# Categorical untouched
assert (X_shifted["category"] == X_test["category"]).all(), \
    "Categorical column modified"

print("✔ DistributionShiftCorruption sanity check PASSED")
