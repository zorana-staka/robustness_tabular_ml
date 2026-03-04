from __future__ import annotations

# Third-party
import numpy as np
import pandas as pd

# Local
from src.corruptions.base import BaseCorruption


class MissingnessCorruption(BaseCorruption):
    """
    Randomly inject missing values (NaN) into feature matrix.

    Semantics:
    - severity = fraction of cells to corrupt (in [0, 1])
    - applied uniformly at random over all feature cells
    - labels are NEVER touched (handled upstream)
    """

    @property
    def name(self) -> str:
        return "missingness"

    def apply(self, X: pd.DataFrame) -> pd.DataFrame:
        if self.severity == 0.0:
            return X.copy()

        X_corr = X.copy()

        n_rows, n_cols = X_corr.shape
        n_cells = n_rows * n_cols
        n_missing = int(self.severity * n_cells)

        if n_missing == 0:
            return X_corr

        # Sample flat indices of cells to corrupt
        flat_indices = self.rng.choice(
            n_cells,
            size=n_missing,
            replace=False,
        )

        # Convert flat indices to (row, col)
        rows = flat_indices // n_cols
        cols = flat_indices % n_cols

        # Inject missingness
        for r, c in zip(rows, cols):
            X_corr.iloc[r, c] = np.nan

        return X_corr
