from __future__ import annotations

# Third-party
import numpy as np
import pandas as pd

# Local
from src.corruptions.base import BaseCorruption


class FeatureMaskingCorruption(BaseCorruption):
    """
    Randomly mask feature values.

    Semantics:
    - severity = fraction of feature cells to mask
    - numeric columns: replaced with NaN
    - categorical columns: replaced with string "__MASK__"
    - labels are never touched
    """

    @property
    def name(self) -> str:
        return "feature_masking"

    def apply(self, X: pd.DataFrame) -> pd.DataFrame:
        if self.severity == 0.0:
            return X.copy()

        X_corr = X.copy()

        n_rows, n_cols = X_corr.shape
        n_cells = n_rows * n_cols
        n_mask = int(self.severity * n_cells)

        if n_mask == 0:
            return X_corr

        flat_indices = self.rng.choice(
            n_cells,
            size=n_mask,
            replace=False,
        )

        rows = flat_indices // n_cols
        cols = flat_indices % n_cols

        for r, c in zip(rows, cols):
            col = X_corr.columns[c]
            if pd.api.types.is_numeric_dtype(X_corr[col]):
                X_corr.iloc[r, c] = np.nan
            else:
                X_corr.iloc[r, c] = "__MASK__"

        return X_corr
