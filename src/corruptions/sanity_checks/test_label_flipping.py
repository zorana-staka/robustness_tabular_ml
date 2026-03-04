from __future__ import annotations

# Third-party
import numpy as np
import pandas as pd

# Local
from src.corruptions.label.label_flipping import LabelFlippingCorruption


# Create test labels (binary + multiclass safe)
np.random.seed(0)

y_test = pd.Series(
    np.random.choice([0, 1, 2], size=10000, p=[0.4, 0.4, 0.2])
)

severity = 0.15
seed = 42

print("Severity:", severity)
print("Seed:", seed)
print("-" * 60)

# Apply corruption
corr = LabelFlippingCorruption(severity=severity, random_state=seed)
y_flipped = corr(y_test)

flip_mask = y_flipped != y_test
observed_ratio = flip_mask.mean()

print("Observed flip ratio:", observed_ratio)
print("Expected ratio:     ", severity)
print("-" * 60)

orig_dist = y_test.value_counts(normalize=True).sort_index()
flipped_dist = y_flipped.value_counts(normalize=True).sort_index()

print("Original class distribution:")
print(orig_dist)
print("-" * 60)

print("Flipped class distribution:")
print(flipped_dist)
print("-" * 60)

# Assertions
assert np.isclose(
    observed_ratio,
    severity,
    rtol=0.1,
), "Observed flip ratio deviates from severity"

# Ensure all flipped labels actually changed
assert (y_flipped[flip_mask] != y_test[flip_mask]).all(), \
    "Some flipped labels did not change value"

# Ensure class set preserved
assert set(y_test.unique()) == set(y_flipped.unique()), \
    "Class set changed after flipping"

print("✔ LabelFlippingCorruption sanity check PASSED")
