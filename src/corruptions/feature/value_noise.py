from __future__ import annotations

# Third-party
import numpy as np
import pandas as pd

# Local
from src.corruptions.base import BaseCorruption


class ValueNoiseCorruption(BaseCorruption):
    """
    Inject random noise into numeric features.

    Semantics:
    - severity controls noise magnitude (relative to feature std)
    - only numeric columns are affected
    - noise is additive, zero-mean
    """

    @property
    def name(self) -> str:
        return "value_noise"

    def apply(self, X: pd.DataFrame) -> pd.DataFrame:
        if self.severity == 0.0:
            return X.copy()

        X_corr = X.copy()

        # Select numeric columns only
        num_cols = X_corr.select_dtypes(include=[np.number]).columns
        if len(num_cols) == 0:
            return X_corr

        for col in num_cols:
            values = X_corr[col].to_numpy()

            # Compute scale (robust to constant columns)
            std = np.nanstd(values)
            if std == 0 or np.isnan(std):
                continue

            noise = self.rng.normal(
                loc=0.0,
                scale=self.severity * std,
                size=len(values),
            )

            X_corr[col] = values + noise

        return X_corr
