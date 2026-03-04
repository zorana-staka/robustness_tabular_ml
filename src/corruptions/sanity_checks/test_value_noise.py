from __future__ import annotations

# Third-party
import numpy as np
import pandas as pd

# Local
from src.corruptions.feature.value_noise import ValueNoiseCorruption


# Create test data (mixed numeric + categorical)
np.random.seed(0)

X_test = pd.DataFrame({
    "f0": np.random.normal(0, 1.0, 10000),
    "f1": np.random.normal(5, 2.0, 10000),
    "f2": np.random.normal(-3, 0.5, 10000),
    "category": ["A", "B", "C", "A"] * 2500,
})

severity = 0.10
seed = 42

print("Severity:", severity)
print("Seed:", seed)
print("-" * 60)

# Apply corruption
corr = ValueNoiseCorruption(severity=severity, random_state=seed)
X_noisy = corr(X_test)

num_cols = X_test.select_dtypes(include="number").columns

orig_std = X_test[num_cols].std()
noise = X_noisy[num_cols] - X_test[num_cols]
noise_std = noise.std()

observed_ratio = noise_std / orig_std

print("Per-column standard deviation check:")
print(
    pd.DataFrame({
        "orig_std": orig_std,
        "noise_std": noise_std,
        "observed_ratio": observed_ratio,
        "expected_ratio": severity,
    })
)

print("-" * 60)

global_rms_ratio = np.sqrt(((noise_std / orig_std) ** 2).mean())

print("Global RMS noise ratio:", global_rms_ratio)
print("Expected ratio:       ", severity)

print("-" * 60)

# Assertions (robust, mathematically correct)
assert np.isclose(
    global_rms_ratio,
    severity,
    rtol=0.1,
), "Global RMS noise ratio deviates too much from expected severity"

assert observed_ratio.between(
    severity * 0.8,
    severity * 1.2,
).all(), "Per-column noise ratios out of expected range"

print("✔ ValueNoiseCorruption sanity check PASSED")
