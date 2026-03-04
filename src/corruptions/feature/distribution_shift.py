from __future__ import annotations

# Third-party
import numpy as np
import pandas as pd

# Local
from src.corruptions.base import BaseCorruption


class DistributionShiftCorruption(BaseCorruption):
    """
    Induce covariate distribution shift on numeric features.

    Semantics:
    - severity controls magnitude of the shift
    - numeric features are shifted as:
        x -> (1 + alpha) * x + beta
      where alpha, beta depend on severity
    - categorical features are untouched
    - labels are never touched
    """

    @property
    def name(self) -> str:
        return "distribution_shift"

    def apply(self, X: pd.DataFrame) -> pd.DataFrame:
        if self.severity == 0.0:
            return X.copy()

        X_corr = X.copy()

        num_cols = X_corr.select_dtypes(include=[np.number]).columns
        if len(num_cols) == 0:
            return X_corr

        # Shift parameters (bounded, symmetric)
        # Chosen to be strong but realistic
        scale_shift = 1.0 + self.severity        # multiplicative
        mean_shift_factor = self.severity        # additive (in std units)

        for col in num_cols:
            values = X_corr[col].to_numpy()

            sigma = np.nanstd(values)
            if sigma == 0 or np.isnan(sigma):
                continue

            # Random sign to avoid deterministic direction
            sign = self.rng.choice([-1.0, 1.0])

            beta = sign * mean_shift_factor * sigma

            X_corr[col] = scale_shift * values + beta

        return X_corr
